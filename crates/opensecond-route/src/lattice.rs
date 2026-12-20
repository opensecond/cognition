//! Stage 0: Decentralized Information Flow Control (DIFC) and Denning trust lattice.
//!
//! Every routing call starts here before any rule, semantic scorer, conformal gate, or online
//! calibrator executes. The lattice models each event with a [`TrustLabel`] and each destination
//! action with a [`SinkClearance`], then checks Denning / Myers-Liskov non-interference:
//!
//! - **Cloud egress ceiling:** if a sink runs in cloud infrastructure (`allows_cloud == true`),
//!   the source label must allow cloud egress (`cloud_allowed == true`) unless an active, scoped
//!   [`DeclassificationGrant`] explicitly permits cloud egress for that exact sink principal.
//! - **Secrecy monotonicity:** `label.secrecy <= sink.max_secrecy`.
//! - **Integrity monotonicity:** `label.integrity >= sink.min_integrity` (never waived by
//!   declassification).
//! - **Audience containment:** every viewer of the sink (`{sink.principal} ∪ sink.audience`) must
//!   be authorized in `label.readers`.
//!
//! [`TrustLattice::admit`] is the **only** constructor of a fresh [`Admissible<A>`] proof token.
//! Because its fields are private and it deliberately does not implement `Deserialize`, Stages 1–3
//! can never inspect, score, force, or return a destination that failed Stage 0.

use std::collections::BTreeSet;
use std::slice;

use serde::{Deserialize, Serialize};

/// Confidentiality level of an event or ceiling of a destination sink.
///
/// Higher values denote more sensitive data; information may only flow upward
/// (`source.secrecy <= sink.max_secrecy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Secrecy {
    /// Safe for broad or public distribution.
    Public = 0,
    /// Internal operational data within a workspace or organization.
    Internal = 1,
    /// Sensitive business, financial, or restricted team material.
    Confidential = 2,
    /// Private personal messages, credentials, health, or family data.
    PersonalPrivate = 3,
}

/// Trustworthiness level of an event or minimum floor required by a sink.
///
/// Higher values denote stronger provenance; information may only flow downward
/// (`source.integrity >= sink.min_integrity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Integrity {
    /// Unverified external input such as inbound messages or third-party webhooks.
    Untrusted = 0,
    /// Authenticated or schema-verified internal source.
    Verified = 1,
    /// Explicitly authored or confirmed by the principal owner.
    OwnerTrusted = 2,
}

/// DIFC security label attached to an inbound event or request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustLabel<P: Ord = String> {
    /// Sensitivity classification of the payload.
    pub secrecy: Secrecy,
    /// Provenance trustworthiness of the payload.
    pub integrity: Integrity,
    /// Principals authorized to read the payload.
    pub readers: BTreeSet<P>,
    /// Whether the payload may leave local hardware for cloud infrastructure.
    pub cloud_allowed: bool,
}

impl<P: Ord> TrustLabel<P> {
    /// Constructs a new [`TrustLabel`] from its lattice components.
    pub fn new(
        secrecy: Secrecy,
        integrity: Integrity,
        readers: impl IntoIterator<Item = P>,
        cloud_allowed: bool,
    ) -> Self {
        Self {
            secrecy,
            integrity,
            readers: readers.into_iter().collect(),
            cloud_allowed,
        }
    }

    /// Returns `true` when the payload must stay on owner hardware.
    ///
    /// A label is local-only when it forbids cloud egress **or** is classified
    /// [`Secrecy::PersonalPrivate`]. The second clause is deliberately stricter than
    /// [`may_flow`]: fallbacks that ship the raw request to a cloud service (such as the
    /// [`CloudFastTriage`](crate::LowResourceFallback::CloudFastTriage) tier) refuse personal
    /// data even if a host mislabels it as cloud-allowed.
    pub fn is_local_only(&self) -> bool {
        !self.cloud_allowed || self.secrecy >= Secrecy::PersonalPrivate
    }
}

/// Security clearance declared by a candidate destination sink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SinkClearance<P: Ord = String> {
    /// Highest secrecy level this sink is permitted to receive.
    pub max_secrecy: Secrecy,
    /// Lowest integrity level this sink accepts.
    pub min_integrity: Integrity,
    /// Whether this sink transmits or persists data in cloud infrastructure.
    ///
    /// When `true`, the source label must set `cloud_allowed = true` (or carry an active
    /// [`DeclassificationGrant`] with `permit_cloud_egress = true`). When `false`, the sink is
    /// strictly local and accepts both local-only and cloud-allowed labels.
    pub allows_cloud: bool,
    /// Owning principal representing the sink.
    pub principal: P,
    /// Additional viewers who can read this sink alongside `principal`.
    ///
    /// Effective viewer set is `{principal} ∪ audience`; every member must appear in
    /// `label.readers` (fail-closed audience containment).
    pub audience: BTreeSet<P>,
}

impl<P: Ord> SinkClearance<P> {
    /// Constructs a clearance with `min_integrity = Integrity::Untrusted` and an empty extra
    /// `audience`.
    pub fn new(max_secrecy: Secrecy, allows_cloud: bool, principal: P) -> Self {
        Self {
            max_secrecy,
            min_integrity: Integrity::Untrusted,
            allows_cloud,
            principal,
            audience: BTreeSet::new(),
        }
    }

    /// Sets the minimum source integrity required by this sink.
    #[must_use]
    pub fn with_min_integrity(mut self, min_integrity: Integrity) -> Self {
        self.min_integrity = min_integrity;
        self
    }

    /// Adds additional viewers whose membership must be contained in `label.readers`.
    #[must_use]
    pub fn with_audience(mut self, viewers: impl IntoIterator<Item = P>) -> Self {
        self.audience = viewers.into_iter().collect();
        self
    }
}

/// A destination action paired with its destination [`SinkClearance`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate<A, P: Ord = String> {
    /// Caller-defined destination or tier action.
    pub action: A,
    /// Security clearance of the destination sink.
    pub clearance: SinkClearance<P>,
}

/// Reason a candidate destination was rejected by Stage 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PruneReason {
    /// Destination uses cloud infrastructure, but the source label forbids cloud egress.
    CloudEgressForbidden,
    /// Source secrecy exceeds the destination's maximum clearance.
    SecrecyExceedsClearance {
        /// Secrecy level of the source event.
        source: Secrecy,
        /// Highest secrecy level permitted by the sink.
        max_allowed: Secrecy,
    },
    /// Source integrity falls below the destination's required floor.
    IntegrityBelowMinimum {
        /// Integrity level of the source event.
        source: Integrity,
        /// Lowest integrity level accepted by the sink.
        required: Integrity,
    },
    /// The sink's principal or one of its additional audience members is not in `label.readers`.
    ReaderNotAuthorized,
}

/// Audit entry recording a candidate removed by Stage 0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunedCandidate<A> {
    /// Action removed from consideration.
    pub action: A,
    /// First lattice constraint violated by this sink.
    pub reason: PruneReason,
}

/// Scoped, time-bounded, auditable authority to relax confidentiality for one sink principal.
///
/// A grant is active only when `issued_at_ms <= now_ms && now_ms < expires_at_ms`. It can lower
/// effective secrecy down to `downgraded_secrecy`, authorize `target_principal` (never arbitrary
/// extra members of `sink.audience`), and permit cloud egress only when `permit_cloud_egress` is
/// explicitly `true`. It **never** waives `min_integrity`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclassificationGrant<P: Ord = String> {
    /// Unique identifier recorded in [`DecisionTrace`](crate::DecisionTrace) audits.
    pub grant_id: String,
    /// Principal that issued the declassification.
    pub granted_by: P,
    /// Exact sink principal permitted to receive the declassified flow.
    pub target_principal: P,
    /// Maximum source secrecy level covered by this grant.
    pub max_source_secrecy: Secrecy,
    /// Effective secrecy level assigned to the flow under this grant.
    pub downgraded_secrecy: Secrecy,
    /// Whether this grant explicitly permits cloud egress for `target_principal`.
    pub permit_cloud_egress: bool,
    /// Inclusive start timestamp in milliseconds supplied by the caller.
    pub issued_at_ms: i64,
    /// Exclusive expiry timestamp in milliseconds supplied by the caller.
    pub expires_at_ms: i64,
    /// Human-readable rationale stored in audit traces.
    pub reason: String,
}

impl<P: Ord> DeclassificationGrant<P> {
    /// Returns `true` when the grant window covers `now_ms`.
    pub fn is_active_at(&self, now_ms: i64) -> bool {
        self.issued_at_ms <= now_ms && now_ms < self.expires_at_ms
    }
}

/// Audit summary of a [`DeclassificationGrant`] exercised during Stage 0 admission.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclassificationRecord {
    /// Identifier of the grant that authorized the flow.
    pub grant_id: String,
    /// Rationale carried by that grant.
    pub reason: String,
}

/// Result of checking whether a labeled event may flow to a single sink.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowVerdict {
    /// Permitted directly by the Denning lattice without declassification.
    Allowed,
    /// Permitted only because a scoped, active [`DeclassificationGrant`] matched.
    AllowedByDeclassification(DeclassificationRecord),
    /// Rejected because no lattice flow or valid grant permitted the sink.
    Denied(PruneReason),
}

/// Checks strict Denning / DIFC non-interference without any declassification grants.
///
/// Returns `Ok(())` if and only if:
/// 1. `!(sink.allows_cloud && !label.cloud_allowed)`
/// 2. `label.secrecy <= sink.max_secrecy`
/// 3. `label.integrity >= sink.min_integrity`
/// 4. `label.readers.contains(&sink.principal)` and every member of `sink.audience` is in
///    `label.readers`.
///
/// # Errors
///
/// Returns the first violated [`PruneReason`] if `label` may not flow to `sink`.
pub fn may_flow<P: Ord>(label: &TrustLabel<P>, sink: &SinkClearance<P>) -> Result<(), PruneReason> {
    if sink.allows_cloud && !label.cloud_allowed {
        return Err(PruneReason::CloudEgressForbidden);
    }
    if label.secrecy > sink.max_secrecy {
        return Err(PruneReason::SecrecyExceedsClearance {
            source: label.secrecy,
            max_allowed: sink.max_secrecy,
        });
    }
    if label.integrity < sink.min_integrity {
        return Err(PruneReason::IntegrityBelowMinimum {
            source: label.integrity,
            required: sink.min_integrity,
        });
    }
    if !label.readers.contains(&sink.principal)
        || sink.audience.iter().any(|v| !label.readers.contains(v))
    {
        return Err(PruneReason::ReaderNotAuthorized);
    }
    Ok(())
}

/// Unforgeable Stage 0 proof token carrying only destinations cleared by [`TrustLattice::admit`].
///
/// Fields are private and `Deserialize` is intentionally omitted so external callers cannot forge
/// an admissible set or sneak a privacy-violating destination past Stage 0:
///
/// ```compile_fail
/// use opensecond_route::Admissible;
///
/// let forged = Admissible {
///     allowed: vec!["cloud-sink"],
///     pruned: vec![],
///     declassifications: vec![],
/// };
/// # let _ = forged;
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Admissible<A> {
    allowed: Vec<A>,
    pruned: Vec<PrunedCandidate<A>>,
    declassifications: Vec<DeclassificationRecord>,
}

impl<A> Admissible<A> {
    /// Returns the slice of destinations cleared by Stage 0.
    pub fn actions(&self) -> &[A] {
        &self.allowed
    }

    /// Number of admissible destinations.
    pub fn len(&self) -> usize {
        self.allowed.len()
    }

    /// Returns `true` when zero destinations survived Stage 0 (or later narrowing).
    pub fn is_empty(&self) -> bool {
        self.allowed.is_empty()
    }

    /// Returns `true` if `action` is inside this admissible set.
    pub fn contains(&self, action: &A) -> bool
    where
        A: PartialEq,
    {
        self.allowed.contains(action)
    }

    /// Iterates over the admissible destinations in admission order.
    pub fn iter(&self) -> slice::Iter<'_, A> {
        self.allowed.iter()
    }

    /// Returns audit entries for destinations pruned by Stage 0.
    pub fn pruned(&self) -> &[PrunedCandidate<A>] {
        &self.pruned
    }

    /// Number of destinations pruned by Stage 0.
    pub fn pruned_count(&self) -> usize {
        self.pruned.len()
    }

    /// Returns audit records for any declassification grants exercised during admission.
    pub fn declassifications(&self) -> &[DeclassificationRecord] {
        &self.declassifications
    }

    /// Monotone narrowing: returns a new [`Admissible<A>`] containing only existing elements that
    /// satisfy `predicate`.
    ///
    /// This can strictly shrink the admitted set (for example, Stage 1 exclusions) and can never
    /// introduce a new destination.
    #[must_use]
    pub fn retain_subset(&self, predicate: impl Fn(&A) -> bool) -> Self
    where
        A: Clone,
    {
        Self {
            allowed: self
                .allowed
                .iter()
                .filter(|action| predicate(action))
                .cloned()
                .collect(),
            pruned: self.pruned.clone(),
            declassifications: self.declassifications.clone(),
        }
    }
}

impl<'a, A> IntoIterator for &'a Admissible<A> {
    type Item = &'a A;
    type IntoIter = slice::Iter<'a, A>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Stage 0 policy kernel combining strict Denning flow checks with explicit, scoped
/// [`DeclassificationGrant`]s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustLattice<P: Ord = String> {
    grants: Vec<DeclassificationGrant<P>>,
}

impl<P: Ord> Default for TrustLattice<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: Ord> TrustLattice<P> {
    /// Creates a strict lattice with zero declassification grants.
    pub fn new() -> Self {
        Self { grants: Vec::new() }
    }

    /// Creates a lattice seeded with explicit declassification grants.
    pub fn with_grants(grants: Vec<DeclassificationGrant<P>>) -> Self {
        Self { grants }
    }

    /// Registers an additional scoped declassification grant.
    pub fn add_grant(&mut self, grant: DeclassificationGrant<P>) {
        self.grants.push(grant);
    }

    /// Returns all configured declassification grants.
    pub fn grants(&self) -> &[DeclassificationGrant<P>] {
        &self.grants
    }

    /// Evaluates whether `label` may flow into `sink` at caller-supplied timestamp `now_ms`.
    pub fn check_flow(
        &self,
        label: &TrustLabel<P>,
        sink: &SinkClearance<P>,
        now_ms: i64,
    ) -> FlowVerdict {
        let original_err = match may_flow(label, sink) {
            Ok(()) => return FlowVerdict::Allowed,
            Err(reason) => reason,
        };

        // Declassification never waives integrity floors.
        if label.integrity < sink.min_integrity {
            return FlowVerdict::Denied(PruneReason::IntegrityBelowMinimum {
                source: label.integrity,
                required: sink.min_integrity,
            });
        }

        // Declassification only ever authorizes the grant's target_principal, never arbitrary
        // additional viewers listed in sink.audience.
        if sink.audience.iter().any(|v| !label.readers.contains(v)) {
            return FlowVerdict::Denied(PruneReason::ReaderNotAuthorized);
        }

        for grant in &self.grants {
            if !grant.is_active_at(now_ms) {
                continue;
            }
            if grant.target_principal != sink.principal {
                continue;
            }
            if label.secrecy > grant.max_source_secrecy {
                continue;
            }

            let effective_cloud = label.cloud_allowed || grant.permit_cloud_egress;
            let effective_secrecy = label.secrecy.min(grant.downgraded_secrecy);

            if sink.allows_cloud && !effective_cloud {
                continue;
            }
            if effective_secrecy > sink.max_secrecy {
                continue;
            }

            return FlowVerdict::AllowedByDeclassification(DeclassificationRecord {
                grant_id: grant.grant_id.clone(),
                reason: grant.reason.clone(),
            });
        }

        FlowVerdict::Denied(original_err)
    }

    /// Filters `candidates` through the lattice and mints the sole [`Admissible<A>`] proof token.
    pub fn admit<A>(
        &self,
        label: &TrustLabel<P>,
        candidates: Vec<Candidate<A, P>>,
        now_ms: i64,
    ) -> Admissible<A> {
        let mut allowed = Vec::new();
        let mut pruned = Vec::new();
        let mut declassifications = Vec::new();

        for candidate in candidates {
            match self.check_flow(label, &candidate.clearance, now_ms) {
                FlowVerdict::Allowed => allowed.push(candidate.action),
                FlowVerdict::AllowedByDeclassification(record) => {
                    allowed.push(candidate.action);
                    declassifications.push(record);
                }
                FlowVerdict::Denied(reason) => pruned.push(PrunedCandidate {
                    action: candidate.action,
                    reason,
                }),
            }
        }

        Admissible {
            allowed,
            pruned,
            declassifications,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn private_label() -> TrustLabel<&'static str> {
        TrustLabel::new(
            Secrecy::PersonalPrivate,
            Integrity::OwnerTrusted,
            ["owner"],
            false,
        )
    }

    fn grant_for(principal: &'static str) -> DeclassificationGrant<&'static str> {
        DeclassificationGrant {
            grant_id: "grant-01".to_string(),
            granted_by: "owner",
            target_principal: principal,
            max_source_secrecy: Secrecy::PersonalPrivate,
            downgraded_secrecy: Secrecy::Internal,
            permit_cloud_egress: true,
            issued_at_ms: 1_000,
            expires_at_ms: 2_000,
            reason: "explicit one-time redacted review".to_string(),
        }
    }

    #[test]
    fn secrecy_and_integrity_order_are_strict() {
        assert!(Secrecy::Public < Secrecy::Internal);
        assert!(Secrecy::Internal < Secrecy::Confidential);
        assert!(Secrecy::Confidential < Secrecy::PersonalPrivate);

        assert!(Integrity::Untrusted < Integrity::Verified);
        assert!(Integrity::Verified < Integrity::OwnerTrusted);

        let label = TrustLabel::new(Secrecy::Internal, Integrity::Verified, ["owner"], true);
        let too_low_secrecy = SinkClearance::new(Secrecy::Public, false, "owner");
        assert_eq!(
            may_flow(&label, &too_low_secrecy),
            Err(PruneReason::SecrecyExceedsClearance {
                source: Secrecy::Internal,
                max_allowed: Secrecy::Public,
            })
        );

        let too_high_integrity = SinkClearance::new(Secrecy::Confidential, false, "owner")
            .with_min_integrity(Integrity::OwnerTrusted);
        assert_eq!(
            may_flow(&label, &too_high_integrity),
            Err(PruneReason::IntegrityBelowMinimum {
                source: Integrity::Verified,
                required: Integrity::OwnerTrusted,
            })
        );
    }

    #[test]
    fn cloud_egress_is_blocked_for_local_only_labels() {
        let label = private_label();
        let cloud_sink = SinkClearance::new(Secrecy::PersonalPrivate, true, "owner");
        let local_sink = SinkClearance::new(Secrecy::PersonalPrivate, false, "owner");

        assert_eq!(
            may_flow(&label, &cloud_sink),
            Err(PruneReason::CloudEgressForbidden)
        );
        assert_eq!(may_flow(&label, &local_sink), Ok(()));
    }

    #[test]
    fn reader_and_audience_containment_fail_closed() {
        let label = TrustLabel::new(
            Secrecy::Confidential,
            Integrity::Verified,
            ["owner", "space:eng"],
            true,
        );

        let unauthorized_principal = SinkClearance::new(Secrecy::Confidential, false, "guest");
        assert_eq!(
            may_flow(&label, &unauthorized_principal),
            Err(PruneReason::ReaderNotAuthorized)
        );

        let unauthorized_audience = SinkClearance::new(Secrecy::Confidential, false, "owner")
            .with_audience(["space:eng", "external:vendor"]);
        assert_eq!(
            may_flow(&label, &unauthorized_audience),
            Err(PruneReason::ReaderNotAuthorized)
        );

        let authorized_audience =
            SinkClearance::new(Secrecy::Confidential, true, "owner").with_audience(["space:eng"]);
        assert_eq!(may_flow(&label, &authorized_audience), Ok(()));
    }

    #[test]
    fn scoped_declassification_allows_only_matching_window_and_principal() {
        let lattice = TrustLattice::with_grants(vec![grant_for("cloud-review")]);
        let label = private_label();
        let cloud_review = SinkClearance::new(Secrecy::Internal, true, "cloud-review");
        let other_cloud = SinkClearance::new(Secrecy::Internal, true, "other-cloud");

        // Active window for target principal succeeds and records audit entry.
        let admitted = lattice.admit(
            &label,
            vec![
                Candidate {
                    action: "review",
                    clearance: cloud_review.clone(),
                },
                Candidate {
                    action: "other",
                    clearance: other_cloud,
                },
            ],
            1_500,
        );
        assert_eq!(admitted.actions(), &["review"]);
        assert_eq!(admitted.pruned_count(), 1);
        assert_eq!(admitted.declassifications().len(), 1);
        assert_eq!(admitted.declassifications()[0].grant_id, "grant-01");

        // Future (before issued_at_ms) and expired (at expires_at_ms) both fail closed.
        assert_eq!(
            lattice.check_flow(&label, &cloud_review, 999),
            FlowVerdict::Denied(PruneReason::CloudEgressForbidden)
        );
        assert_eq!(
            lattice.check_flow(&label, &cloud_review, 2_000),
            FlowVerdict::Denied(PruneReason::CloudEgressForbidden)
        );
    }

    #[test]
    fn declassification_respects_cloud_flag_secrecy_cap_audience_and_integrity() {
        let label = TrustLabel::new(
            Secrecy::PersonalPrivate,
            Integrity::Untrusted,
            ["owner"],
            false,
        );

        let mut no_cloud_grant = grant_for("sink");
        no_cloud_grant.permit_cloud_egress = false;
        let lattice = TrustLattice::with_grants(vec![no_cloud_grant]);
        let cloud_sink = SinkClearance::new(Secrecy::Internal, true, "sink");
        assert!(matches!(
            lattice.check_flow(&label, &cloud_sink, 1_500),
            FlowVerdict::Denied(PruneReason::CloudEgressForbidden)
        ));

        let mut low_cap_grant = grant_for("sink");
        low_cap_grant.max_source_secrecy = Secrecy::Confidential;
        let lattice = TrustLattice::with_grants(vec![low_cap_grant]);
        assert!(matches!(
            lattice.check_flow(&label, &cloud_sink, 1_500),
            FlowVerdict::Denied(PruneReason::CloudEgressForbidden)
        ));

        // Integrity floor is never waived by a declassification grant.
        let lattice = TrustLattice::with_grants(vec![grant_for("sink")]);
        let strict_integrity_sink = SinkClearance::new(Secrecy::Internal, true, "sink")
            .with_min_integrity(Integrity::OwnerTrusted);
        assert_eq!(
            lattice.check_flow(&label, &strict_integrity_sink, 1_500),
            FlowVerdict::Denied(PruneReason::IntegrityBelowMinimum {
                source: Integrity::Untrusted,
                required: Integrity::OwnerTrusted,
            })
        );

        // Unauthorized extra audience member is never authorized by target_principal grant.
        let extra_audience_sink =
            SinkClearance::new(Secrecy::Internal, true, "sink").with_audience(["unlisted"]);
        assert_eq!(
            lattice.check_flow(&label, &extra_audience_sink, 1_500),
            FlowVerdict::Denied(PruneReason::ReaderNotAuthorized)
        );
    }

    #[test]
    fn retain_subset_only_shrinks_admissible_set() {
        let lattice = TrustLattice::new();
        let label = private_label();
        let admitted = lattice.admit(
            &label,
            vec![
                Candidate {
                    action: "local-a",
                    clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
                },
                Candidate {
                    action: "local-b",
                    clearance: SinkClearance::new(Secrecy::PersonalPrivate, false, "owner"),
                },
                Candidate {
                    action: "cloud-c",
                    clearance: SinkClearance::new(Secrecy::PersonalPrivate, true, "owner"),
                },
            ],
            0,
        );
        assert_eq!(admitted.actions(), &["local-a", "local-b"]);
        assert_eq!(admitted.pruned_count(), 1);

        let narrowed = admitted.retain_subset(|a| *a != "local-a");
        assert_eq!(narrowed.actions(), &["local-b"]);
        assert_eq!(narrowed.pruned_count(), 1);
    }
}
