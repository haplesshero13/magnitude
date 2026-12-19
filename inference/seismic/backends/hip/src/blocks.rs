//! Device storage as ranges of blocks (`seismic_compiler::blocks`): each
//! block is one `hipMalloc` of whole allocation granules, freed once it holds
//! no range.

use crate::driver::{self, Allocation, Context, DriverError};
use seismic_compiler::blocks::{
    charge_block_for, first_fit_where, halve_block_candidate, largest_shared_where,
    takes_own_block, FreeRanges, PackedBlock, BLOCK_CAP_BYTES,
};
use seismic_compiler::errors::ExecutionError;
use seismic_memory::entry::{Backed, CarvableCharge, Carved, Entry, Wiring};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

const MINIMUM_ALIGNMENT: u64 = 256;

struct Block {
    backed: Backed<Allocation, CarvableCharge>,
    owner: Weak<dyn Entry>,
    dedicated: bool,
    free: Mutex<FreeRanges>,
}

impl Block {
    fn ranges(&self) -> MutexGuard<'_, FreeRanges> {
        self.free
            .lock()
            .expect("block free list lock is never poisoned")
    }

    fn belongs_to(&self, entry: &Arc<dyn Entry>) -> bool {
        self.owner
            .upgrade()
            .is_some_and(|owner| Arc::ptr_eq(&owner, entry))
    }
}

impl PackedBlock for Block {
    fn bytes(&self) -> u64 {
        self.backed.bytes as u64
    }
    fn own(&self) -> bool {
        self.dedicated
    }
    fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        self.ranges().take(bytes, alignment)
    }
}

pub(crate) struct Blocks {
    context: Arc<Context>,
    own: Arc<dyn Entry>,
    granularity: u64,
    blocks: Mutex<Vec<Arc<Block>>>,
}

impl Blocks {
    pub(crate) fn new(context: Arc<Context>, own: Arc<dyn Entry>) -> Result<Self, DriverError> {
        Ok(Self {
            granularity: driver::allocation_granularity(&context)?,
            context,
            own,
            blocks: Mutex::new(Vec::new()),
        })
    }

    fn blocks(&self) -> MutexGuard<'_, Vec<Arc<Block>>> {
        self.blocks
            .lock()
            .expect("block list lock is never poisoned")
    }

    pub(crate) fn allocate(
        self: &Arc<Self>,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Range, ExecutionError> {
        let bytes = bytes.max(1);
        let alignment = alignment.max(MINIMUM_ALIGNMENT);
        let mut blocks = self.blocks();
        let found = first_fit_where(&blocks, bytes, alignment, |block| block.belongs_to(entry))
            .map(|(index, offset)| (blocks[index].clone(), offset));
        let (block, offset, carved) = match found {
            Some((block, offset)) => {
                let carved = block.backed.charge().carve(entry, bytes);
                (block, offset, carved)
            }
            None => {
                let needed = bytes
                    .checked_next_multiple_of(self.granularity)
                    .ok_or_else(|| {
                        ExecutionError::AllocationFailed("HIP block size overflows".into())
                    })?;
                let change = self.own.change();
                let (remainder, first) = charge_block_for(
                    &change,
                    &self.own,
                    entry,
                    largest_shared_where(&blocks, |block| block.belongs_to(entry)),
                    BLOCK_CAP_BYTES,
                    bytes,
                    self.granularity,
                )?;
                let (backed, carved) = Backed::allocate_carvable_with_first_in(
                    &change,
                    remainder,
                    first,
                    |charging, first_bytes| loop {
                        let candidate = charging
                            .bytes()
                            .checked_add(first_bytes)
                            .expect("carvable block bytes overflow");
                        let host_size = usize::try_from(candidate).map_err(|_| {
                            ExecutionError::AllocationFailed(
                                "HIP allocation exceeds host address space".into(),
                            )
                        })?;
                        match Allocation::new(&self.context, host_size) {
                            Ok(allocation) => break Ok(allocation),
                            Err(error)
                                if error.code == crate::executor::OUT_OF_MEMORY
                                    && candidate > needed =>
                            {
                                let next =
                                    halve_block_candidate(candidate, needed, self.granularity);
                                charging.shrink(candidate - next);
                            }
                            Err(error) => {
                                break Err(crate::executor::allocation_error(candidate, || {
                                    crate::executor::device_free(&self.context)
                                })(error));
                            }
                        }
                    },
                )?;
                let size = backed.charge().bytes();
                let block = Arc::new(Block {
                    backed,
                    owner: Arc::downgrade(entry),
                    dedicated: takes_own_block(bytes, BLOCK_CAP_BYTES),
                    free: Mutex::new(FreeRanges::new(size)),
                });
                let offset = block
                    .ranges()
                    .take(bytes, alignment)
                    .expect("a new block holds its first allocation");
                blocks.push(block.clone());
                (block, offset, carved)
            }
        };
        Ok(Range {
            carved: Some(carved),
            blocks: self.clone(),
            block,
            offset,
            bytes,
        })
    }

    pub(crate) fn allocate_block(
        &self,
        bytes: u64,
        entry: &Arc<dyn Entry>,
        fill: seismic_memory::SlabFill,
    ) -> Result<DeviceBlock, ExecutionError> {
        let size = bytes
            .max(1)
            .checked_next_multiple_of(self.granularity)
            .ok_or_else(|| ExecutionError::AllocationFailed("HIP block size overflows".into()))?;
        let host = usize::try_from(size).map_err(|_| {
            ExecutionError::AllocationFailed("HIP allocation exceeds host address space".into())
        })?;
        let refused = || {
            crate::executor::allocation_error(size, || crate::executor::device_free(&self.context))
        };
        let backed = Backed::take(entry, size, Wiring::Pageable, |_| {
            let allocation = Allocation::new(&self.context, host).map_err(refused())?;
            if fill == seismic_memory::SlabFill::Zeroed {
                driver::zero(&self.context, allocation.pointer, host).map_err(refused())?;
            }
            Ok::<_, ExecutionError>(allocation)
        })?;
        Ok(DeviceBlock { backed })
    }

    fn release(&self, range: &Range) {
        let mut blocks = self.blocks();
        if range.block.ranges().give(range.offset, range.bytes) {
            let index = blocks
                .iter()
                .position(|block| Arc::ptr_eq(block, &range.block))
                .expect("a live range's block belongs to its device");
            blocks.remove(index);
        }
    }
}

pub(crate) struct Range {
    carved: Option<Carved>,
    blocks: Arc<Blocks>,
    block: Arc<Block>,
    offset: u64,
    bytes: u64,
}

impl Range {
    pub(crate) fn pointer(&self) -> u64 {
        self.block.backed.pointer + self.offset
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn upload_at(&self, offset: usize, bytes: &[u8]) -> Result<(), DriverError> {
        self.assert_within(offset, bytes.len(), "upload_at");
        driver::upload(&self.blocks.context, self.pointer() + offset as u64, bytes)
    }

    pub(crate) fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<(), DriverError> {
        self.assert_within(offset, bytes.len(), "download_at");
        driver::download(&self.blocks.context, self.pointer() + offset as u64, bytes)
    }

    fn assert_within(&self, offset: usize, length: usize, operation: &str) {
        assert_within(offset, length, self.bytes, &format!("Range::{operation}"));
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        drop(self.carved.take());
        self.blocks.release(self);
    }
}

pub(crate) struct DeviceBlock {
    backed: Backed<Allocation>,
}

impl DeviceBlock {
    pub(crate) fn pointer(&self) -> u64 {
        self.backed.pointer
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.backed.bytes as u64
    }

    pub(crate) fn upload_at(&self, offset: usize, bytes: &[u8]) -> Result<(), DriverError> {
        assert_within(offset, bytes.len(), self.bytes(), "DeviceBlock::upload_at");
        driver::upload(&self.backed.context, self.pointer() + offset as u64, bytes)
    }

    pub(crate) fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<(), DriverError> {
        assert_within(offset, bytes.len(), self.bytes(), "DeviceBlock::download_at");
        driver::download(&self.backed.context, self.pointer() + offset as u64, bytes)
    }
}

fn assert_within(offset: usize, length: usize, limit: u64, operation: &str) {
    assert!(
        (offset as u64)
            .checked_add(length as u64)
            .is_some_and(|end| end <= limit),
        "{operation} precondition: [{offset}, {offset}+{length}) exceeds {limit} bytes"
    );
}
