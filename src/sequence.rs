//! 어텐션이 쌓는 키와 값.
//!
//! 원본은 언제나 주 메모리에 있다. GPU는 사본을 갖고 계산한 뒤 새로 생긴 부분을 곧바로 되돌린다. 그래서 GPU가
//! 도중에 멈춰도 CPU가 이어서 계산할 수 있고, 두 장치를 호출마다 바꿔 써도 된다.

use crate::error::{Error, Result};
use crate::program::MemoryShape;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// 덩어리 하나에 담는 자리 수.
pub(crate) const CHUNK: usize = 128;

/// 커널마다 다른 번호.
pub(crate) fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// 이어지는 행들의 상태. [`crate::Kernel::sequence`]로 만들고 [`crate::Kernel::extend`]에 넘긴다.
///
/// 복제하면 지금까지의 상태에서 갈라진 두 흐름이 된다. 쌓인 값은 고칠 때까지 함께 쓴다.
#[derive(Debug, Clone)]
pub struct Sequence {
    pub(crate) kernel: u64,
    pub(crate) len: usize,
    pub(crate) memories: Vec<Memory>,
}

impl Sequence {
    pub(crate) fn new(kernel: u64, shapes: &[MemoryShape]) -> Self {
        Self {
            kernel,
            len: 0,
            memories: shapes.iter().map(|s| Memory::new(*s)).collect(),
        }
    }

    /// 지금까지 계산한 행 수.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 앞에서부터 `len`행만 남긴다. 이미 그보다 짧으면 그대로 둔다.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.len = len;
        for m in &mut self.memories {
            m.truncate(self.len);
        }
    }

    /// 쌓인 키와 값이 주 메모리에서 차지하는 바이트. GPU를 쓰면 GPU에도 같은 크기의 사본이 있다.
    pub fn bytes(&self) -> usize {
        self.memories
            .iter()
            .map(|m| m.chunks.len() * m.shape.chunk_len() * 2)
            .sum()
    }

    pub(crate) fn check(&self, kernel: u64) -> Result<()> {
        if self.kernel == kernel {
            Ok(())
        } else {
            Err(Error::Shape(
                "the sequence belongs to another kernel".into(),
            ))
        }
    }
}

impl MemoryShape {
    /// 덩어리 하나의 원소 수.
    pub fn chunk_len(self) -> usize {
        self.heads * 2 * CHUNK * self.dim
    }
    /// 덩어리 안에서 머리 하나의 키가 시작하는 곳. 값은 그 뒤에 온다.
    pub fn keys_at(self, head: usize) -> usize {
        head * 2 * CHUNK * self.dim
    }
    pub fn values_at(self, head: usize) -> usize {
        self.keys_at(head) + CHUNK * self.dim
    }
}

/// 어텐션 하나의 키와 값. 16비트 부동소수점으로 담는다.
///
/// 덩어리의 배치는 `[머리]{키 [자리][원소], 값 [원소][자리]}`다. 점수는 키 하나를, 결과는 원소 하나를 연속으로
/// 읽는다. 두 장치가 같은 배치를 쓰므로 그대로 복사한다.
#[derive(Debug)]
pub(crate) struct Memory {
    pub shape: MemoryShape,
    pub chunks: Vec<Arc<Vec<u16>>>,
    #[cfg(feature = "gpu")]
    pub mirror: Option<crate::backend::gpu::Mirror>,
}

impl Clone for Memory {
    fn clone(&self) -> Self {
        Self {
            chunks: self.chunks.clone(),
            ..Self::new(self.shape)
        }
    }
}

impl Memory {
    fn new(shape: MemoryShape) -> Self {
        Self {
            shape,
            chunks: vec![],
            #[cfg(feature = "gpu")]
            mirror: None,
        }
    }

    /// GPU 사본에서 앞의 `len`자리만 믿는다.
    pub fn distrust(&mut self, len: usize) {
        #[cfg(feature = "gpu")]
        if let Some(m) = &mut self.mirror {
            m.valid = m.valid.min(len);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = len;
    }

    /// GPU 사본을 버린다.
    pub fn forget_mirror(&mut self) {
        #[cfg(feature = "gpu")]
        {
            self.mirror = None;
        }
    }

    pub fn truncate(&mut self, len: usize) {
        if len >= self.chunks.len() * CHUNK {
            return;
        }
        self.chunks.truncate(len.div_ceil(CHUNK));
        self.distrust(len / CHUNK * CHUNK);
        // 가려진 자리에도 가중치 0을 곱하므로, 유한하지 않은 값이 남아 있으면 결과를 망친다.
        let (shape, kept) = (self.shape, len % CHUNK);
        if kept > 0
            && let Some(last) = self.chunks.last_mut()
        {
            let last = Arc::make_mut(last);
            for h in 0..shape.heads {
                last[shape.keys_at(h) + kept * shape.dim..shape.values_at(h)].fill(0);
                for line in last[shape.values_at(h)..][..CHUNK * shape.dim].chunks_exact_mut(CHUNK)
                {
                    line[kept..].fill(0);
                }
            }
        }
    }

    /// `first`번째 자리부터 쓸 수 있게 덩어리를 마련하고, 쓸 덩어리들을 돌려준다.
    pub fn writable(&mut self, first: usize, rows: usize) -> Vec<&mut [u16]> {
        self.distrust(first);
        let end = (first + rows).div_ceil(CHUNK);
        while self.chunks.len() < end {
            self.chunks.push(Arc::new(vec![0; self.shape.chunk_len()]));
        }
        self.chunks[first / CHUNK..end]
            .iter_mut()
            .map(|c| Arc::make_mut(c).as_mut_slice())
            .collect()
    }
}
