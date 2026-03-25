import torch
from tqdm import tqdm
from abc import ABC, abstractmethod
import sys
from ..configs import *
from ..data import WhisperDataLoader
from ..audio import LogMelSpectogram
from ..speech_segmenter import SpeechSegmenter


class NoneTokenizer:
    def __init__(self):
        self.sot_prev = 0
        self.silent_token = 0
        self.no_timestamps = 0
        self.timestamp_begin = 0
    
    def sot_sequence(self, task=None, lang=None):
        return [task, lang]

    def encode(self, text):
        return [0]


def fix_batch_param(param, default_value, N):
    if param is None:
        param = N*[default_value]
    elif type(param) == type(default_value):
        param = N*[param]
    elif len(param) != N:
        param = N*[param[0]]

    return param


class WhisperModel(ABC):
    def __init__(self,
                 tokenizer=None,
                 vad_model=None,
                 n_mels=80,
                 device="cuda",
                 device_index=0,
                 compute_type="int8_float16",
                 merge_chunks=False,
                 dta_padding=3.0,
                 use_dynamic_time_axis = False,
                 max_speech_len=29.0,
                 max_text_token_len=MAX_TEXT_TOKEN_LENGTH,
                 without_timestamps=True,
                 speech_segmenter_options={}):
        
        # Configure Params
        self.device = device
        self.device_index = device_index
        self.compute_type = compute_type

        self.n_mels = n_mels
        self.merge_chunks = merge_chunks
        self.max_speech_len = max_speech_len

        self.dta_padding = dta_padding
        self.use_dynamic_time_axis = use_dynamic_time_axis

        self.without_timestamps = without_timestamps
        self.max_text_token_len = max_text_token_len

        self.vad_model = vad_model
        self.speech_segmenter_options = speech_segmenter_options
        self.speech_segmenter_options['max_seg_len'] = self.max_speech_len

        # Tokenizer
        if tokenizer is None:
            tokenizer = NoneTokenizer()

        self.tokenizer = tokenizer

        self._init_dependables()


    def _init_dependables(self):
        # Rescaled Params
        self.dta_padding = int(self.dta_padding*SAMPLE_RATE)
        self.max_initial_prompt_len = self.max_text_token_len//2 -1

        # Load Pre Processor
        self.preprocessor = LogMelSpectogram(n_mels=self.n_mels).to(self.device)

        # Load Speech Segmenter
        self.speech_segmenter = SpeechSegmenter(self.vad_model, device=self.device, **self.speech_segmenter_options)

        # Load Data Loader
        self.data_loader = WhisperDataLoader(
            self.device, self.tokenizer, self.speech_segmenter, 
            dta_padding=self.dta_padding,
            without_timestamps=self.without_timestamps, 
            max_speech_len=self.max_speech_len, 
            max_initial_prompt_len=self.max_initial_prompt_len, 
            use_dynamic_time_axis=self.use_dynamic_time_axis,
            merge_chunks=self.merge_chunks
        )

    def update_params(self, params={}):
        for key, value in params.items():
            setattr(self, key, value)
        
        self._init_dependables()

    
    @abstractmethod
    def generate_segment_batched(self, features, prompts):
        pass
        
    @torch.no_grad()
    def transcribe(self, audio_signals, chunk_start_ends, lang_codes=None, tasks=None, initial_prompts=None, batch_size=8):
        """
        audio_signals: list of ndarray，每个 ndarray 对应完整音频
        chunk_start_ends: list of list of (start, end)，每个音频对应的 VAD chunk（秒）
        lang_codes: list[str] 或单 str
        tasks: list[str] 或单 str
        initial_prompts: list[str] 或单 str
        batch_size: 微批量大小
        """
        import torch
        from tqdm import tqdm
        import sys
        import numpy as np
        print(f"[ERROR] audio_signals={len(audio_signals)}, chunk_start_ends={len(chunk_start_ends)}, batch_size={batch_size}", file=sys.stderr, flush=True)
        N = len(audio_signals)
        lang_codes = fix_batch_param(lang_codes, 'en', N)
        tasks = fix_batch_param(tasks, 'transcribe', N)
        initial_prompts = fix_batch_param(initial_prompts, None, N)

        responses = [[] for _ in audio_signals]
        pbar_pos = 0

        # 构建所有 chunk 列表
        all_chunks = []
        for file_id, (audio, chunks, lang, task, prompt) in enumerate(zip(audio_signals, chunk_start_ends, lang_codes, tasks, initial_prompts)):
            sr = getattr(self, 'sampling_rate', 16000)
            for st, et in chunks:
                chunk_audio = audio[int(st*sr):int(et*sr)]
                seq_len = len(chunk_audio)

                # prompt tokens
                if prompt:
                    initial_prompt_tokens = self.tokenizer.encode(" " + prompt.strip())[-getattr(self, "max_initial_prompt_len", 223):]
                else:
                    initial_prompt_tokens = []

                # 生成 prompt
                prompt_tokens = self.tokenizer.sot_sequence(task=task, lang=lang)
                if getattr(self, "without_timestamps", True):
                    prompt_tokens.append(self.tokenizer.no_timestamps)
                else:
                    prompt_tokens.append(self.tokenizer.timestamp_begin)

                all_chunks.append((chunk_audio, prompt_tokens, initial_prompt_tokens, seq_len, file_id, st, et))

        # -------------------- 微批处理 --------------------
        print(f"[ERROR] devic", file=sys.stderr, flush=True)
        # with tqdm(total=len(all_chunks), desc="Transcribing") as pbar:
        
        batch_index = 0
        for batch_start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[batch_start:batch_start+batch_size]

            # 1. 准备原始音频波形 (ndarray -> tensor)
            max_len = max([c[3] for c in batch])
            
            # --- 关键修改点 1: 必须赋值回变量，且必须 .to(self.device) ---
            signals = torch.stack([
                torch.from_numpy(np.pad(c[0], (0, max_len - len(c[0])))).float() 
                for c in batch
            ]).to(self.device)  # 这里的 self.device 必须是 'cuda:0'
            
            # --- 关键修改点 2: seq_len 也要移动到同一个设备 ---
            seq_len = torch.tensor([c[3] for c in batch], dtype=torch.int64).to(self.device)

            batch_index = batch_index + 1
            print(f"[ERROR] 处理batch batch_index={batch_index}", file=sys.stderr, flush=True)
            sys.stderr.flush()
            try:
                # 2. 调用预处理器 (此时 signals 在 GPU, 预处理器的 window 也在 GPU)
                # 如果这一行报错，说明 self.device 和 preprocessor 所在的 GPU 不一致
                # print(f"[ERROR] device={signals.device}", file=sys.stderr, flush=True)
                # print(f"[ERROR] preprocessor device = {next(self.preprocessor.parameters()).device if list(self.preprocessor.parameters()) else 'no params'}", file=sys.stderr, flush=True)

                mels, seq_len = self.preprocessor(signals, seq_len)

                batch_prompts = [c[1] + c[2] for c in batch]
                batch_meta = [{'file_id': c[4], 'start_time': c[5], 'end_time': c[6]} for c in batch]

                # 3. 推理 (mels 已经在 GPU 上了)
                outputs = self.generate_segment_batched(
                    mels, 
                    batch_prompts, 
                    seq_len, 
                    batch_meta
                )
            except Exception as e:
                # 打印详细堆栈，确认是否还是 stft 报错
                import traceback
                print(f"[ERROR] Batch 报错: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                outputs = [None for _ in batch]


            # 组装结果
            for out_idx, meta in enumerate(batch_meta):
                responses[meta['file_id']].append({
                    **(outputs[out_idx] if outputs[out_idx] else {}),
                    'start_time': round(meta['start_time'], 3),
                    'end_time': round(meta['end_time'], 3)
                })

                # pbar.update(len(batch))

        return responses




    # def transcribe(self, audio_signals, lang_codes=None, tasks=None, initial_prompts=None, batch_size=8):
    #     print(f"[ERROR] audio_signals={len(audio_signals)}, tasks={len(tasks)}, batch_size={batch_size}", file=sys.stderr, flush=True)
    #     """
    #     audio_signals: list of ndarray 或 torch tensor
    #     """
    #     N = len(audio_signals)
    #     lang_codes = fix_batch_param(lang_codes, 'en', N)
    #     tasks = fix_batch_param(tasks, 'transcribe', N)
    #     initial_prompts = fix_batch_param(initial_prompts, None, N)
            
    #     responses = [[] for _ in audio_signals]
        
    #     pbar_pos = 0
    #     with tqdm(total=N*100, desc=f"Transcribing") as pbar:
    #         for signals, prompts, seq_len, seg_metadata, pbar_update in self.data_loader(
    #             audio_signals, lang_codes, tasks, initial_prompts, batch_size=batch_size, use_vad=False
    #         ):
    #             mels, seq_len = self.preprocessor(signals, seq_len)
     
    #             res = self.generate_segment_batched(mels.to(self.device), prompts, seq_len, seg_metadata)

    #             for res_idx, _seg_metadata in enumerate(seg_metadata):
    #                 responses[_seg_metadata['file_id']].append({
    #                     **res[res_idx],
    #                     'start_time': round(_seg_metadata['start_time'], 3),
    #                     'end_time': round(_seg_metadata['end_time'], 3)
    #                 })
                
    #             if pbar_pos <= pbar.total:
    #                 pbar_pos += pbar_update
    #                 pbar.update(pbar_update)
            
    #         pbar.update(pbar.total - pbar_pos)
        
    #     return responses


    @torch.no_grad()
    def transcribe_with_vad(self, audio_signals, lang_codes=None, tasks=None, initial_prompts=None, batch_size=8):
        """
        audio_signals: list of ndarray 或 torch tensor
        """
        N = len(audio_signals)
        lang_codes = fix_batch_param(lang_codes, 'en', N)
        tasks = fix_batch_param(tasks, 'transcribe', N)
        initial_prompts = fix_batch_param(initial_prompts, None, N)
            
        responses = [[] for _ in audio_signals]
        
        pbar_pos = 0
        with tqdm(total=N*100, desc=f"Transcribing") as pbar:
            for signals, prompts, seq_len, seg_metadata, pbar_update in self.data_loader(
                audio_signals, lang_codes, tasks, initial_prompts, batch_size=batch_size
            ):
                mels, seq_len = self.preprocessor(signals, seq_len)
                res = self.generate_segment_batched(mels.to(self.device), prompts, seq_len, seg_metadata)

                for res_idx, _seg_metadata in enumerate(seg_metadata):
                    responses[_seg_metadata['file_id']].append({
                        **res[res_idx],
                        'start_time': round(_seg_metadata['start_time'], 3),
                        'end_time': round(_seg_metadata['end_time'], 3)
                    })
                
                if pbar_pos <= pbar.total:
                    pbar_pos += pbar_update
                    pbar.update(pbar_update)
            
            pbar.update(pbar.total - pbar_pos)
        
        return responses
