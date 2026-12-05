------------------------- MODULE ReviewPublication -------------------------
EXTENDS Naturals, FiniteSets

Original == [target |-> "main", base |-> "b1", start |-> "s1", head |-> "h1"]
Retargeted == [target |-> "release", base |-> "b2", start |-> "s2", head |-> "h1"]
Pushed == [Original EXCEPT !.head = "h2"]
Revisions == {Original, Retargeted, Pushed}
Attempts == 1..2
Summary == 0
Finding == 1
Markers == {Summary, Finding}
Requests == Attempts \X Markers

VARIABLES plan, client, remote
vars == <<plan, client, remote>>
PlannedMarkers == IF plan.verdict = "findings" THEN Markers ELSE {Summary}
AcceptedMarkers == {result.request[2] : result \in remote.notes}
Request == <<client.attempt, client.marker>>
Current == remote.revision = Original

Init ==
    /\ plan \in [verdict : {"findings", "clean", "incomplete"}, autoApprove : BOOLEAN,
                  saved : {FALSE}, completed : {FALSE}]
    /\ client = [step |-> "save", attempt |-> 1, marker |-> Summary, seen |-> {}, afterApproval |-> FALSE]
    /\ remote = [revision |-> Original, pending |-> {}, notes |-> {},
                   approvalRequests |-> {}, approvals |-> {}]

SavePlan ==
    /\ client.step = "save"
    /\ plan' = [plan EXCEPT !.saved = TRUE]
    /\ client' = [client EXCEPT !.step = "scan"]
    /\ UNCHANGED remote

ScanMarkers ==
    /\ client.step = "scan"
    /\ client' = [client EXCEPT !.step = "select", !.seen = AcceptedMarkers,
                              !.marker = IF Finding \in PlannedMarkers THEN Finding ELSE Summary]
    /\ UNCHANGED <<plan, remote>>

NextMarker ==
    IF client.marker = Finding THEN [client EXCEPT !.step = "select", !.marker = Summary]
    ELSE [client EXCEPT !.step = "complete"]

SelectMarker ==
    /\ client.step = "select"
    /\ client' = IF client.marker \in client.seen THEN NextMarker
                 ELSE [client EXCEPT !.step = "checkRevision"]
    /\ UNCHANGED <<plan, remote>>

CheckRevision ==
    /\ client.step = "checkRevision"
    /\ client' = [client EXCEPT !.step =
        IF ~Current THEN "superseded"
        ELSE IF client.marker = Summary /\ plan.autoApprove /\ plan.verdict = "clean"
                /\ ~client.afterApproval THEN "approve"
        ELSE "post"]
    /\ UNCHANGED <<plan, remote>>

RequestApproval ==
    /\ client.step = "approve"
    /\ client' = [client EXCEPT !.step = "approvalPending"]
    /\ remote' = [remote EXCEPT !.approvalRequests = @ \cup {<<client.attempt, Original.head>>}]
    /\ UNCHANGED plan

ResolveApproval(accepted) ==
    /\ client.step = "approvalPending"
    /\ accepted => remote.revision.head = Original.head
    /\ client' = [client EXCEPT !.step = "checkRevision", !.afterApproval = TRUE]
    /\ remote' = IF accepted THEN
        [remote EXCEPT !.approvals = @ \cup {<<client.attempt, remote.revision.head>>}]
        ELSE remote
    /\ UNCHANGED plan

PostNote ==
    /\ client.step = "post"
    /\ client' = [client EXCEPT !.step = "waiting"]
    /\ remote' = [remote EXCEPT !.pending = @ \cup {Request}]
    /\ UNCHANGED plan

AcceptNote(request) ==
    \* GitLab may finish handling the request after the caller times out.
    /\ request \in remote.pending
    /\ remote' = [remote EXCEPT !.pending = @ \ {request},
                     !.notes = @ \cup {[request |-> request, revision |-> remote.revision]}]
    /\ UNCHANGED <<plan, client>>

ReceiveReply ==
    /\ client.step = "waiting"
    /\ \E result \in remote.notes : result.request = Request
    /\ client' = NextMarker
    /\ UNCHANGED <<plan, remote>>

Retry ==
    /\ client.attempt < 2
    /\ client.step \in {"waiting", "complete"}
    /\ client' = [client EXCEPT !.step = IF Current THEN "scan" ELSE "superseded",
                              !.attempt = @ + 1, !.afterApproval = FALSE]
    /\ UNCHANGED <<plan, remote>>

Complete ==
    /\ client.step = "complete"
    /\ plan' = [plan EXCEPT !.completed = TRUE]
    /\ client' = [client EXCEPT !.step = "done"]
    /\ UNCHANGED remote

UpdateRevision ==
    /\ \E revision \in Revisions \ {remote.revision} :
        remote' = [remote EXCEPT !.revision = revision]
    /\ UNCHANGED <<plan, client>>

Next ==
    \/ SavePlan \/ ScanMarkers \/ SelectMarker \/ CheckRevision
    \/ RequestApproval \/ ResolveApproval(TRUE) \/ ResolveApproval(FALSE)
    \/ PostNote \/ ReceiveReply \/ Retry \/ Complete \/ UpdateRevision
    \/ \E request \in Requests : AcceptNote(request)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ plan \in [verdict : {"findings", "clean", "incomplete"}, autoApprove : BOOLEAN,
                  saved : BOOLEAN, completed : BOOLEAN]
    /\ client.attempt \in Attempts
    /\ client.marker \in Markers
    /\ client.seen \subseteq Markers
    /\ client.afterApproval \in BOOLEAN
    /\ remote.revision \in Revisions
    /\ remote.pending \subseteq Requests
    /\ remote.notes \subseteq [request : Requests, revision : Revisions]
    /\ remote.approvalRequests \subseteq (Attempts \X {"h1", "h2"})
    /\ remote.approvals \subseteq (Attempts \X {"h1", "h2"})

SavedBeforePublishing ==
    (remote.pending # {} \/ remote.notes # {} \/ remote.approvalRequests # {}) => plan.saved

CompletedPlanHasNotes ==
    plan.completed => plan.saved /\ PlannedMarkers \subseteq AcceptedMarkers

ApprovalUsesReviewedHead ==
    /\ remote.approvalRequests # {} => plan.autoApprove /\ plan.verdict = "clean"
    /\ remote.approvalRequests \subseteq (Attempts \X {Original.head})
    /\ remote.approvals \subseteq remote.approvalRequests

\* The negative configurations check these stronger guarantees independently.
SummaryOnCurrentRevision ==
    \A result \in remote.notes : result.request[2] = Summary => result.revision = Original

UniqueMarkers ==
    \A marker \in Markers :
        Cardinality({result \in remote.notes : result.request[2] = marker}) <= 1

=============================================================================
