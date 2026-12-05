---------------------------- MODULE ReviewQueue ----------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Jobs, MaxAttempts, MaxRestarts, WorkerSlots, ProjectLimit

\* Each job denotes a distinct (project, delivery).
Project(j) == IF j = "otherProject" THEN 2 ELSE 1
MergeRequest(j) == <<Project(j), IF j = "otherMR" THEN 2 ELSE 1>>
Projects == {Project(j) : j \in Jobs}
CompatibilityPoll == "compatibilityPoll"

VARIABLES rows, holders, orphans, restarts
vars == <<rows, holders, orphans, restarts>>

NewJob == [state |-> "queued", phase |-> "review", attempts |-> 0, ready |-> TRUE]
Running == {j \in Jobs : rows[j].state = "running"}

Init ==
    /\ rows = [j \in Jobs |-> [NewJob EXCEPT !.state = "absent"]]
    /\ holders = {}
    /\ orphans = {}
    /\ restarts = 0

Enqueue(j, retryFailed) ==
    /\ j # CompatibilityPoll
    /\ rows[j].state = "absent" \/ (retryFailed /\ rows[j].state = "failed")
    /\ rows' = [rows EXCEPT ![j] = NewJob]
    /\ UNCHANGED <<holders, orphans, restarts>>

EnqueueCompatibilityPoll ==
    /\ CompatibilityPoll \in Jobs
    /\ rows[CompatibilityPoll].state \in {"absent", "done", "failed"}
    /\ rows' = [rows EXCEPT ![CompatibilityPoll] = NewJob]
    /\ UNCHANGED <<holders, orphans, restarts>>

Claim(j) ==
    /\ rows[j].state = "queued" /\ rows[j].ready
    /\ Cardinality(Running) < WorkerSlots
    /\ Cardinality({k \in Running : Project(k) = Project(j)}) < ProjectLimit
    /\ \A k \in Running : MergeRequest(k) # MergeRequest(j)
    /\ rows' = [rows EXCEPT ![j].state = "running", ![j].attempts = @ + 1]
    /\ UNCHANGED <<holders, orphans, restarts>>

StartChild(j) ==
    /\ j \in Running
    /\ \A k \in holders : MergeRequest(k) # MergeRequest(j)
    /\ holders' = holders \cup {j}
    /\ UNCHANGED <<rows, orphans, restarts>>

ResolvedRow(j, succeeded) ==
    LET row == rows[j] IN
    IF succeeded THEN
        [NewJob EXCEPT !.phase = row.phase,
            !.state = IF row.phase = "review" THEN "done" ELSE "failed"]
    ELSE IF row.attempts < MaxAttempts THEN
        [row EXCEPT !.state = "queued", !.ready = FALSE]
    ELSE IF row.phase = "review" THEN
        [NewJob EXCEPT !.phase = "failureComment"]
    \* Terminal rows retain only their outcome and phase in this abstraction.
    ELSE [NewJob EXCEPT !.state = "failed", !.phase = "failureComment"]

Resolve(j, succeeded) ==
    /\ j \in Running \cap (holders \ orphans)
    /\ rows' = [rows EXCEPT ![j] = ResolvedRow(j, succeeded)]
    /\ holders' = holders \ {j}
    /\ UNCHANGED <<orphans, restarts>>

FailToStart(j) ==
    \* Includes submission failure or a lock still held by an orphaned child.
    /\ j \in Running \ (holders \ orphans)
    /\ rows' = [rows EXCEPT ![j] = ResolvedRow(j, FALSE)]
    /\ UNCHANGED <<holders, orphans, restarts>>

RetryDelayElapsed(j) ==
    /\ rows[j].state = "queued" /\ ~rows[j].ready
    /\ rows' = [rows EXCEPT ![j].ready = TRUE]
    /\ UNCHANGED <<holders, orphans, restarts>>

Restart ==
    /\ restarts < MaxRestarts
    /\ rows' = [j \in Jobs |->
        IF j \in Running THEN [rows[j] EXCEPT !.state = "queued"] ELSE rows[j]]
    /\ orphans' = holders
    /\ restarts' = restarts + 1
    /\ UNCHANGED holders

ExitOrphan(j) ==
    /\ j \in orphans
    /\ holders' = holders \ {j}
    /\ orphans' = orphans \ {j}
    /\ UNCHANGED <<rows, restarts>>

Next ==
    \/ Restart \/ EnqueueCompatibilityPoll
    \/ \E j \in Jobs :
        \/ Enqueue(j, FALSE) \/ Enqueue(j, TRUE)
        \/ Claim(j) \/ StartChild(j) \/ FailToStart(j)
        \/ Resolve(j, FALSE) \/ Resolve(j, TRUE)
        \/ RetryDelayElapsed(j) \/ ExitOrphan(j)

Fairness ==
    \A j \in Jobs :
        /\ SF_vars(Claim(j))
        /\ WF_vars(StartChild(j) \/ FailToStart(j))
        /\ WF_vars(Resolve(j, FALSE) \/ Resolve(j, TRUE))
        /\ WF_vars(RetryDelayElapsed(j))
        /\ WF_vars(ExitOrphan(j))

SafetySpec == Init /\ [][Next]_vars
ProgressSpec == SafetySpec /\ Fairness

TypeOK ==
    /\ rows \in [Jobs -> [state : {"absent", "queued", "running", "done", "failed"},
                          phase : {"review", "failureComment"},
                          attempts : 0..(MaxAttempts + MaxRestarts), ready : BOOLEAN]]
    /\ holders \subseteq Jobs
    /\ orphans \subseteq holders
    /\ restarts \in 0..MaxRestarts

ClaimLimits ==
    /\ Cardinality(Running) <= WorkerSlots
    /\ \A p \in Projects : Cardinality({j \in Running : Project(j) = p}) <= ProjectLimit
    /\ \A j, k \in Running : MergeRequest(j) = MergeRequest(k) => j = k

ChildExclusion ==
    /\ holders \ orphans \subseteq Running
    /\ \A j, k \in holders : MergeRequest(j) = MergeRequest(k) => j = k

TerminalPhase ==
    \A j \in Jobs :
        /\ (rows[j].state = "failed" => rows[j].phase = "failureComment")
        /\ (rows[j].state = "done" => rows[j].phase = "review")

RetryTransitions ==
    \A j \in Running :
        LET old == rows[j] IN
        LET new == rows'[j] IN
        /\ (new.state = "queued" /\ ~new.ready =>
               old.attempts < MaxAttempts /\ new.attempts = old.attempts /\ new.phase = old.phase)
        /\ (old.phase = "review" /\ new.phase = "failureComment" =>
               old.attempts >= MaxAttempts /\ new.state = "queued" /\ new.attempts = 0 /\ new.ready)

RetryPolicy == [][RetryTransitions]_vars

EventualTerminal ==
    \A j \in Jobs : (rows[j].state \in {"queued", "running"}) ~>
        (rows[j].state \in {"done", "failed"})

=============================================================================
