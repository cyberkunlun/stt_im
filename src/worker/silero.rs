use ndarray::{Array1, Array2, ArrayD, OwnedRepr};
use ort::session::Session;
use ort::value::Value;
use std::mem::take;
use std::path::Path;
use ndarray::s;
#[derive(Debug)]
pub struct Silero {
    session: Session,
    sample_rate: Array1<i64>,
    state: ArrayD<f32>,
    context: Array1<f32>,
    context_size: usize,
}

impl Silero {
    pub fn new(
        sample_rate: super::utils::SampleRate,
        model_path: impl AsRef<Path>,
    ) -> Result<Self, ort::Error> {
        let session = Session::builder()?.commit_from_file(model_path)?;
        let state = ArrayD::<f32>::zeros([2, 1, 128].as_slice());
        let sample_rate_val: i64 = sample_rate.into();
        let context_size = if sample_rate_val == 16000 { 64 } else { 32 };
        let context = Array1::<f32>::zeros(context_size);
        let sample_rate = Array1::from_shape_vec([1], vec![sample_rate_val]).unwrap();
        Ok(Self {
            session,
            sample_rate,
            state,
            context,
            context_size,
        })
    }

    pub fn reset(&mut self) {
        self.state = ArrayD::<f32>::zeros([2, 1, 128].as_slice());
        self.context = Array1::<f32>::zeros(self.context_size);
    }

    pub fn calc_level(&mut self, audio_frame: &[i16]) -> Result<f32, ort::Error> {
        if audio_frame.is_empty() {
            return Ok(0.0);
        }

        let window_size = 512; // 每次处理 512 个采样点
        let mut all_probs = Vec::new();

        for chunk in audio_frame.chunks(window_size) {
            // 1. 转为 f32 并归一化
            let chunk_f32: Vec<f32> = chunk.iter().map(|&x| x as f32 / 32768.0).collect();

            // 2. 拼接 context
            let mut input_with_context = Vec::with_capacity(self.context.len() + chunk_f32.len());
            input_with_context.extend_from_slice(self.context.as_slice().unwrap());
            input_with_context.extend_from_slice(&chunk_f32);

            let frame =
                Array2::<f32>::from_shape_vec([1, input_with_context.len()], input_with_context)
                    .unwrap();
            let frame_value = Value::from_array(frame)?;
            let state_value = Value::from_array(take(&mut self.state))?;
            let sr_value = Value::from_array(self.sample_rate.clone())?;

            // 3. 推理
            let res = self.session.run([
                (&frame_value).into(),
                (&state_value).into(),
                (&sr_value).into(),
            ])?;

            // 4. 更新状态
            let (shape, state_data) = res["stateN"].try_extract_tensor::<f32>()?;
            let shape_usize: Vec<usize> = shape.as_ref().iter().map(|&d| d as usize).collect();
            self.state =
                ArrayD::from_shape_vec(shape_usize.as_slice(), state_data.to_vec()).unwrap();

            // 5. 收集概率
            let prob = *res["output"]
                .try_extract_tensor::<f32>()?
                .1
                .first()
                .unwrap();
            all_probs.push(prob);

            // 6. 更新 context
            let ctx_len = self.context.len().min(chunk_f32.len());
            self.context
                .slice_mut(s![..ctx_len])
                .assign(&Array1::from_vec(
                    chunk_f32[chunk_f32.len() - ctx_len..].to_vec(),
                ));
        }

        // 返回整段音频的平均概率，也可以返回 max 或最后一帧
        Ok(all_probs.iter().sum::<f32>() / all_probs.len() as f32)
    }
}
