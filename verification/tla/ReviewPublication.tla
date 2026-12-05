------------------------- MODULE ReviewPublication -------------------------
EXTENDS Naturals, FiniteSets

Original == [target |-> "main", base |-> "b1", start |-> "s1", head |-> "h1"]
Retargeted == [target |-> "release", base |-> "b2", start |-> "s2", head |-> "h1"]
Pushed == [Original EXCEPT !.head = "h2"]
Revisions == {Original, Retargeted, Pushed}
Attempts == 1..2
Summary == 0
Chunks == {1, 2}
Markers == {Summary} \cup Chunks
Requests == Attempts \X Markers

VARIABLES plan, client, remote
vars == <<plan, client, remote>>
PlannedMarkers == IF plan.verdict = "findings" THEN Markers ELSE {Summary}
AcceptedMarkers == {result.request[2] : result \in remote.notes}
Request == <<client.attempt, client.marker>>
Current == remote.revision = Original
AllChunksDone == \A c \in Chunks : plan.chunkDone[c]

Init ==
    /\ plan \in [verdict : {"findings", "clean", "incomplete"}, autoApprove : BOOLEAN,
                  chunkSaved : {[c \in Chunks |-> FALSE]},
                  chunkDone : {[c \in Chunks |-> FALSE]},
                  saved : {FALSE}, completed : {FALSE}]
    /\ client = [step |-> "saveChunk", attempt |-> 1, chunk |-> 1, marker |-> 1,
                 seen |-> {}, afterApproval |-> FALSE]
    /\ remote = [revision |-> Original, pending |-> {}, notes |-> {},
                   approvalRequests |-> {}, approvals |-> {}]

AdvanceAfterChunk(c) ==
    IF c = 1 THEN
        [client EXCEPT !.step = "saveChunk", !.chunk = 2, !.marker = 2]
    ELSE
        [client EXCEPT !.step = "savePlan", !.marker = Summary]

SaveChunk ==
    /\ client.step = "saveChunk"
    /\ LET c == client.chunk IN
       /\ ~plan.chunkSaved[c]
       /\ IF plan.verdict = "findings" THEN
              /\ plan' = [plan EXCEPT !.chunkSaved[c] = TRUE]
              /\ client' = [client EXCEPT !.step = "scan", !.marker = c]
          ELSE
              /\ plan' = [plan EXCEPT !.chunkSaved[c] = TRUE, !.chunkDone[c] = TRUE]
              /\ client' = AdvanceAfterChunk(c)
    /\ UNCHANGED remote

SavePlan ==
    /\ client.step = "savePlan"
    /\ AllChunksDone
    /\ plan' = [plan EXCEPT !.saved = TRUE]
    /\ client' = [client EXCEPT !.step = "scan", !.marker = Summary]
    /\ UNCHANGED remote

ScanMarkers ==
    /\ client.step = "scan"
    /\ client' = [client EXCEPT !.step = "select", !.seen = AcceptedMarkers]
    /\ UNCHANGED <<plan, remote>>

SelectMarker ==
    /\ client.step = "select"
    /\ IF client.marker \in client.seen THEN
           IF client.marker \in Chunks THEN
               /\ plan' = [plan EXCEPT !.chunkDone[client.marker] = TRUE]
               /\ client' = AdvanceAfterChunk(client.marker)
           ELSE
               /\ client' = [client EXCEPT !.step = "complete"]
               /\ UNCHANGED plan
       ELSE
           /\ client' = [client EXCEPT !.step = "checkRevision"]
           /\ UNCHANGED plan
    /\ UNCHANGED remote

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
    /\ IF client.marker \in Chunks THEN
           /\ plan' = [plan EXCEPT !.chunkDone[client.marker] = TRUE]
           /\ client' = AdvanceAfterChunk(client.marker)
       ELSE
           /\ client' = [client EXCEPT !.step = "complete"]
           /\ UNCHANGED plan
    /\ UNCHANGED remote

Retry ==
    /\ client.attempt < 2
    /\ client.step \in {"waiting", "complete"}
    /\ client' =
        IF ~Current THEN
            [client EXCEPT !.step = "superseded", !.attempt = @ + 1, !.afterApproval = FALSE]
        ELSE IF ~plan.chunkDone[1] THEN
            [client EXCEPT !.step = IF plan.chunkSaved[1] THEN "scan" ELSE "saveChunk",
                           !.attempt = @ + 1, !.chunk = 1, !.marker = 1, !.afterApproval = FALSE]
        ELSE IF ~plan.chunkDone[2] THEN
            [client EXCEPT !.step = IF plan.chunkSaved[2] THEN "scan" ELSE "saveChunk",
                           !.attempt = @ + 1, !.chunk = 2, !.marker = 2, !.afterApproval = FALSE]
        ELSE
            [client EXCEPT !.step = IF plan.saved THEN "scan" ELSE "savePlan",
                           !.attempt = @ + 1, !.marker = Summary, !.afterApproval = FALSE]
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
    \/ SaveChunk \/ SavePlan \/ ScanMarkers \/ SelectMarker \/ CheckRevision
    \/ RequestApproval \/ ResolveApproval(TRUE) \/ ResolveApproval(FALSE)
    \/ PostNote \/ ReceiveReply \/ Retry \/ Complete \/ UpdateRevision
    \/ \E request \in Requests : AcceptNote(request)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ plan \in [verdict : {"findings", "clean", "incomplete"}, autoApprove : BOOLEAN,
                  chunkSaved : [Chunks -> BOOLEAN], chunkDone : [Chunks -> BOOLEAN],
                  saved : BOOLEAN, completed : BOOLEAN]
    /\ client.attempt \in Attempts
    /\ client.chunk \in Chunks
    /\ client.marker \in Markers
    /\ client.seen \subseteq Markers
    /\ client.afterApproval \in BOOLEAN
    /\ remote.revision \in Revisions
    /\ remote.pending \subseteq Requests
    /\ remote.notes \subseteq [request : Requests, revision : Revisions]
    /\ remote.approvalRequests \subseteq (Attempts \X {"h1", "h2"})
    /\ remote.approvals \subseteq (Attempts \X {"h1", "h2"})

SavedBeforePublishing ==
    /\ \A c \in Chunks :
        ((\E r \in remote.pending : r[2] = c) \/ (\E n \in remote.notes : n.request[2] = c))
            => plan.chunkSaved[c]
    /\ ((\E r \in remote.pending : r[2] = Summary)
        \/ (\E n \in remote.notes : n.request[2] = Summary)
        \/ remote.approvalRequests # {})
            => (plan.saved /\ AllChunksDone)

CompletedPlanHasNotes ==
    plan.completed => plan.saved /\ AllChunksDone /\ PlannedMarkers \subseteq AcceptedMarkers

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
