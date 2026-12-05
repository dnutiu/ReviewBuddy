--------------------- MODULE CompatibilityPublication --------------------
EXTENDS Naturals, FiniteSets

\* Project 2 shares a group with the owner. Project 3 is linked but denied.
Owner == 1
Projects == {Owner, 2, 3}
Companions == Projects \ {Owner}
Groups == {{Owner, 2}}
CanShare(project) == project = Owner \/ \E group \in Groups : {Owner, project} \subseteq group
Permitted == {project \in Projects : CanShare(project)}
Attempts == 1..2
Revisions == 1..2

Reports == [status : {"missing", "active", "inactive"}, links : SUBSET Companions,
            evidence : SUBSET (Projects \X Revisions)]
Missing == [status |-> "missing", links |-> {}, evidence |-> {}]

VARIABLES heads, links, client, saved, requests, notes
vars == <<heads, links, client, saved, requests, notes>>

Report ==
    IF links = {} THEN [Missing EXCEPT !.status = "inactive"]
    ELSE [status |-> "active", links |-> links,
          evidence |-> {<<p, heads[p]>> : p \in ({Owner} \cup (links \cap Permitted))}]

NoRequest == [note |-> 0, report |-> Missing, pending |-> FALSE]
EmptyNote == [report |-> Missing, atWrite |-> Missing]
NoteIDs == {i \in Attempts : notes[i] # EmptyNote}

Init ==
    /\ heads = [p \in Projects |-> 1]
    /\ links = Companions
    /\ client = [step |-> "idle", attempt |-> 0, report |-> Missing, seen |-> 0]
    /\ saved = [report |-> Missing, published |-> FALSE]
    /\ requests = [i \in Attempts |-> NoRequest]
    /\ notes = [i \in Attempts |-> EmptyNote]

Prepare ==
    /\ client.step = "idle"
    /\ client.attempt < 2
    /\ links # {} \/ saved.report # Missing
    /\ saved.report # Report \/ ~saved.published
    \* A saved report at this revision can be reused after a restart.
    /\ client' = [client EXCEPT !.step = "prepared", !.attempt = @ + 1, !.report = Report]
    /\ UNCHANGED <<heads, links, saved, requests, notes>>

CheckAndSave ==
    /\ client.step = "prepared"
    /\ client' = [client EXCEPT !.step = IF client.report = Report THEN "saved" ELSE "idle"]
    /\ saved' = IF client.report = Report /\ client.report.status = "active"
                THEN [report |-> client.report, published |-> FALSE]
                ELSE saved
    /\ UNCHANGED <<heads, links, requests, notes>>

ReadMarker ==
    /\ client.step = "saved"
    /\ client' = [client EXCEPT !.step = "scanned",
        !.seen = IF NoteIDs = {} THEN 0 ELSE CHOOSE i \in NoteIDs : TRUE]
    /\ UNCHANGED <<heads, links, saved, requests, notes>>

SubmitWrite ==
    /\ client.step = "scanned"
    /\ LET id == IF client.seen = 0 THEN client.attempt ELSE client.seen IN
        requests' = [requests EXCEPT ![client.attempt] =
            [note |-> id, report |-> client.report, pending |-> TRUE]]
    /\ client' = [client EXCEPT !.step = "waiting"]
    /\ UNCHANGED <<heads, links, saved, notes>>

AcceptWrite(i) ==
    \* GitLab can accept a POST after its caller times out.
    /\ requests[i].pending
    /\ notes' = [notes EXCEPT ![requests[i].note] =
                    [report |-> requests[i].report, atWrite |-> Report]]
    /\ requests' = [requests EXCEPT ![i].pending = FALSE]
    /\ UNCHANGED <<heads, links, client, saved>>

Acknowledge ==
    /\ client.step = "waiting"
    /\ ~requests[client.attempt].pending
    /\ saved' = [report |-> client.report, published |-> TRUE]
    /\ client' = [client EXCEPT !.step = "idle"]
    /\ UNCHANGED <<heads, links, requests, notes>>

Restart ==
    /\ client.step = "waiting"
    /\ client' = [client EXCEPT !.step = "idle"]
    /\ UNCHANGED <<heads, links, saved, requests, notes>>

UpdateCompanion ==
    /\ heads[2] = 1
    /\ heads' = [heads EXCEPT ![2] = 2]
    /\ UNCHANGED <<links, client, saved, requests, notes>>

RemoveLinks ==
    /\ links # {}
    /\ links' = {}
    /\ UNCHANGED <<heads, client, saved, requests, notes>>

Next ==
    \/ Prepare \/ CheckAndSave \/ ReadMarker \/ SubmitWrite \/ Acknowledge
    \/ Restart \/ UpdateCompanion \/ RemoveLinks
    \/ \E i \in Attempts : AcceptWrite(i)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ heads \in [Projects -> Revisions]
    /\ links \subseteq Companions
    /\ client \in [step : {"idle", "prepared", "saved", "scanned", "waiting"},
                   attempt : 0..2, report : Reports, seen : 0..2]
    /\ saved \in [report : Reports, published : BOOLEAN]
    /\ requests \in [Attempts -> [note : 0..2, report : Reports, pending : BOOLEAN]]
    /\ notes \in [Attempts -> [report : Reports, atWrite : Reports]]

AuthorisedEvidence ==
    \A entry \in ({saved.report} \cup {requests[i].report : i \in Attempts}
                                \cup {notes[i].report : i \in Attempts}) :
        \A revision \in entry.evidence : revision[1] \in Permitted

CheckedBeforeSubmitting ==
    (client.step \in {"saved", "scanned", "waiting"} /\ client.report.status = "active") =>
        saved.report = client.report

AcknowledgedCurrentReportHasNote ==
    (saved.published /\ saved.report = Report) =>
        \E i \in NoteIDs : notes[i].report = saved.report

\* These stronger properties deliberately fail in the negative configurations.
CurrentAtAcceptance ==
    \A i \in NoteIDs : notes[i].report = notes[i].atWrite

UniqueCompatibilityMarker == Cardinality(NoteIDs) <= 1

==========================================================================
