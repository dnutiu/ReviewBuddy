/- Model the deterministic parts of evaluate_review and plan_publication.
   Finding keys take Python's casefolded and stripped title as input. -/
namespace ReviewPolicy

inductive Verdict where
  | clean | findings | incomplete
  deriving DecidableEq

inductive Side where
  | old | new | file
  deriving DecidableEq

structure FileDiff where
  oldPath : String
  newPath : String
  additions : List Int
  removals : List Int

structure DiffRefs where
  base : String
  start : String
  head : String
  deriving DecidableEq

structure FindingKey where
  path : String
  side : Side
  line : Int
  normalizedTitle : String
  deriving DecidableEq

structure Position where
  refs : DiffRefs
  oldPath : String
  newPath : String
  side : Side
  line : Int
  deriving DecidableEq

structure VerifiedFinding where
  key : FindingKey
  position : Option Position
  deriving DecidableEq

def changedLine (finding : FindingKey) (file : FileDiff) : Prop :=
  match finding.side with
  | .old => finding.path = file.oldPath ∧ finding.line ∈ file.removals
  | .new => finding.path = file.newPath ∧ finding.line ∈ file.additions
  | .file => False

instance (finding : FindingKey) (file : FileDiff) : Decidable (changedLine finding file) := by
  unfold changedLine
  cases finding.side <;> infer_instance

def findPosition (patch : List FileDiff) (refs : DiffRefs) (finding : FindingKey) :
    Option Position :=
  (patch.find? (fun file => decide (changedLine finding file))).map fun file =>
    ⟨refs, file.oldPath, file.newPath, finding.side, finding.line⟩

theorem inline_position_matches_changed_line
    (patch : List FileDiff) (refs : DiffRefs) (finding : FindingKey) (position : Position)
    (found : findPosition patch refs finding = some position) :
    ∃ file ∈ patch, changedLine finding file ∧
      position = ⟨refs, file.oldPath, file.newPath, finding.side, finding.line⟩ := by
  unfold findPosition at found
  cases selected : patch.find? (fun file => decide (changedLine finding file)) with
  | none => simp [selected] at found
  | some file =>
    have isChanged := List.find?_some
      (p := fun member => decide (changedLine finding member)) (a := file) selected
    have member : file ∈ patch := List.mem_of_find?_eq_some selected
    exact ⟨file, member, of_decide_eq_true isChanged, (by simpa [selected] using found.symm)⟩

def verifyFinding (patch : List FileDiff) (refs : DiffRefs) (finding : FindingKey) :
    Option VerifiedFinding :=
  match findPosition patch refs finding with
  | some position => some ⟨finding, some position⟩
  | none =>
    if finding.side = .file ∧ finding.line = 0 ∧
        patch.any (fun file => finding.path == file.oldPath || finding.path == file.newPath) then
      some ⟨finding, none⟩
    else none

def deduplicate (seen : List FindingKey) : List VerifiedFinding → List VerifiedFinding
  | [] => []
  | finding :: rest =>
    if finding.key ∈ seen then deduplicate seen rest
    else finding :: deduplicate (finding.key :: seen) rest

theorem deduplicate_keys (seen : List FindingKey) (findings : List VerifiedFinding) :
    let keys := (deduplicate seen findings).map VerifiedFinding.key
    keys.Nodup ∧ ∀ key ∈ seen, key ∉ keys := by
  induction findings generalizing seen with
  | nil => simp [deduplicate]
  | cons finding rest ih =>
    by_cases duplicate : finding.key ∈ seen
    · simpa [deduplicate, duplicate] using ih seen
    · have tail := ih (finding.key :: seen)
      simp only [deduplicate, ite_eq_right duplicate, List.map_cons, List.nodup_cons]
      refine ⟨⟨tail.2 _ (by simp), tail.1⟩, ?_⟩
      intro key keySeen keyKept
      rcases List.mem_cons.mp keyKept with equal | inTail
      · exact duplicate (equal ▸ keySeen)
      · exact tail.2 key (List.mem_cons_of_mem _ keySeen) inTail

def evaluateReview (patch : List FileDiff) (refs : DiffRefs) (patchLimited : Bool)
    (reported : Verdict) (findings : List FindingKey) : Verdict × List VerifiedFinding :=
  let candidates := (findings.take 20).map (verifyFinding patch refs)
  let kept := deduplicate [] (candidates.filterMap id)
  let limited := patchLimited || candidates.any Option.isNone ||
    decide (20 < findings.length) || decide (reported = .incomplete)
  let clean := decide (reported = .clean) && !limited && findings.isEmpty
  let verdict := if limited || (kept.isEmpty && !clean) then .incomplete
    else if clean then .clean else .findings
  (verdict, kept)

def shouldApprove (enabled : Bool) (verdict : Verdict) : Bool :=
  enabled && decide (verdict = .clean)

theorem approval_requires_enabled_clean (enabled : Bool) (verdict : Verdict)
    (approved : shouldApprove enabled verdict = true) :
    enabled = true ∧ verdict = .clean := by
  simpa [shouldApprove] using approved

theorem clean_verdict_requires_clean_input (patch : List FileDiff) (refs : DiffRefs)
    (patchLimited : Bool) (reported : Verdict) (findings : List FindingKey) :
    (evaluateReview patch refs patchLimited reported findings).1 = .clean ↔
      reported = .clean ∧ patchLimited = false ∧ findings = [] := by
  cases findings with
  | nil => cases patchLimited <;> cases reported <;> simp [evaluateReview, deduplicate]
  | cons finding rest =>
    simp only [evaluateReview, List.isEmpty_cons, Bool.and_false, Bool.not_false]
    split <;> simp

theorem patch_limitations_preclude_approval (patch : List FileDiff) (refs : DiffRefs)
    (enabled : Bool) (reported : Verdict) (findings : List FindingKey) :
    shouldApprove enabled (evaluateReview patch refs true reported findings).1 = false := by
  simp [shouldApprove, evaluateReview]

theorem evaluated_findings_have_unique_keys (patch : List FileDiff) (refs : DiffRefs)
    (patchLimited : Bool) (reported : Verdict) (findings : List FindingKey) :
    ((evaluateReview patch refs patchLimited reported findings).2.map VerifiedFinding.key).Nodup :=
  (deduplicate_keys [] _).1

private def renamedFile : FileDiff := ⟨"old.conf", "new.conf", [7], [5]⟩
private def refs : DiffRefs := ⟨"base", "start", "head"⟩
private def removal : FindingKey := ⟨"old.conf", .old, 5, "removed fallback"⟩
private def wrongSide : FindingKey := ⟨"old.conf", .new, 5, "removed fallback"⟩
private def fileFinding : FindingKey := ⟨"new.conf", .file, 0, "configuration"⟩

example : (evaluateReview [renamedFile] refs false .findings [removal, removal]).2 =
    [⟨removal, some ⟨refs, "old.conf", "new.conf", .old, 5⟩⟩] := by decide

example : evaluateReview [renamedFile] refs false .clean [wrongSide] = (.incomplete, []) := by
  decide

example : evaluateReview [renamedFile] refs false .findings [fileFinding] =
    (.findings, [⟨fileFinding, none⟩]) := by decide

example : (evaluateReview [renamedFile] refs false .findings (List.replicate 21 removal)).1
    = .incomplete := by decide

example : shouldApprove true (evaluateReview [renamedFile] refs false .clean []).1 = true := by
  decide

/- Use resolved project IDs and citations whose source checks have already run. -/
def mayShareEvidence (groups : List (List Nat)) (owner companion : Nat) : Bool :=
  owner == companion || groups.any (fun group => group.contains owner && group.contains companion)

theorem evidence_sharing_requires_a_common_group
    (groups : List (List Nat)) (owner companion : Nat) :
    mayShareEvidence groups owner companion = true ↔
      owner = companion ∨ ∃ group ∈ groups, owner ∈ group ∧ companion ∈ group := by
  simp [mayShareEvidence]

theorem evidence_sharing_is_symmetric
    (groups : List (List Nat)) (owner companion : Nat) :
    mayShareEvidence groups owner companion = true ↔
      mayShareEvidence groups companion owner = true := by
  rw [evidence_sharing_requires_a_common_group, evidence_sharing_requires_a_common_group]
  simp only [eq_comm, and_comm]

structure Citation where
  member : Nat
  sourceVerified : Bool

def verifyCompatibilityFinding : List Citation → Bool
  | [left, right] => left.member != right.member && left.sourceVerified && right.sourceVerified
  | _ => false

theorem compatibility_finding_requires_two_verified_members
    (evidence : List Citation) (verified : verifyCompatibilityFinding evidence = true) :
    ∃ left right, evidence = [left, right] ∧ left.member ≠ right.member ∧
      left.sourceVerified = true ∧ right.sourceVerified = true := by
  match evidence with
  | [left, right] =>
    have checks :
        (left.member ≠ right.member ∧ left.sourceVerified = true) ∧
          right.sourceVerified = true := by
      simpa [verifyCompatibilityFinding] using verified
    exact ⟨left, right, rfl, checks.1.1, checks.1.2, checks.2⟩
  | [] | [_] | _ :: _ :: _ :: _ =>
    simp [verifyCompatibilityFinding] at verified

inductive ReviewKind where
  | individual | compatibility

def shouldApproveReview (kind : ReviewKind) (enabled : Bool) (verdict : Verdict) : Bool :=
  match kind with
  | .individual => shouldApprove enabled verdict
  | .compatibility => false

theorem compatibility_review_is_advisory (enabled : Bool) (verdict : Verdict) :
    shouldApproveReview .compatibility enabled verdict = false := by rfl

example : mayShareEvidence [[1, 2], [2, 3]] 1 3 = false := by decide

end ReviewPolicy
