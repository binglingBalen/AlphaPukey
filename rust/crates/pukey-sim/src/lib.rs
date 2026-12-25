pub mod action;
pub mod belief;
pub mod data;
pub mod obs;
pub mod rng;
pub mod state;

pub use action::{Action, NUM_ACTIONS, NUM_CARD_TYPES};
pub use belief::{BoardBelief, WeightedWorlds};
pub use data::{GameData, SoulTechTree};
pub use obs::{
    GLOBAL_COOL_FATAL_OFFSET, GLOBAL_MAX_OVERKILL_OFFSET, SLOT_P_OVERKILL_OFFSET, SLOT_P_DRAW_OFFSET, GLOBAL_DIM, OBS_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_FIRST_PICK_OFFSET,
    SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET,
};
pub use rng::Rng;
pub use state::{
    ChallengeState, HandBuf, MAX_SNAPSHOT_JSON_BYTES, Phase, ROUND_TURN_GAMMA, StepResult,
};

pub fn round_start_gamma(round: usize, lp: i32, enabled: bool) -> f32 {
    if enabled && (round<=18 || lp<=1) {0.997} else {ROUND_TURN_GAMMA}
}

pub const BANDS: [(usize,usize);6] = [(1,9),(10,14),(15,26),(27,55),(56,97),(98,99)];
pub fn band(round:usize) -> usize {
    BANDS.iter().position(|&(_,hi)|round<=hi).unwrap_or(5)
}
impl ChallengeState {
    /// LP cannot change during combat. A Win-Shop belongs to the upcoming combat.
    pub fn gamma_at_entry(&self, enabled:bool) -> f32 {
        round_start_gamma(self.rounds_cleared()+1,self.lp,enabled)
    }
}
