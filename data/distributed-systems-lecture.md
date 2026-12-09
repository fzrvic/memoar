# Distributed Systems Lecture 03: Raft Consensus

## Overview & Roles

Raft is a consensus algorithm designed to manage a replicated log across a cluster of nodes while remaining understandable. Every server in a Raft cluster is in one of three states: **Leader**, **Follower**, or **Candidate**. Under normal operation, there is a single leader and all other nodes are followers.

- **Leader**: Handles all client requests, appends commands to its local log, and replicates entries to followers via `AppendEntries` RPCs.
- **Follower**: Passive nodes that respond to RPCs from leaders and candidates. If a follower receives no communication within its election timeout, it assumes the leader has crashed.
- **Candidate**: A node seeking election to become the new leader by sending `RequestVote` RPCs to other cluster members.

## Leader Election & Randomized Election Timeouts

Raft uses a heartbeat mechanism to trigger leader election. The leader sends periodic empty `AppendEntries` RPCs (heartbeats) to all followers to maintain authority.

If a follower receives no heartbeat before its **election timeout** expires (typically `150 ms` to `300 ms`), it increments its `currentTerm`, transitions to the **Candidate** state, votes for itself, and issues `RequestVote` RPCs to every other node.

To prevent **split votes** (where multiple followers become candidates simultaneously and divide the votes so no node reaches a majority), Raft uses **randomized election timeouts**. Each node picks a random timeout independently from `[150 ms, 300 ms]`. Because one node's timer almost always expires first, it gathers a majority of votes and sends heartbeats before other followers time out. If a split vote still occurs, candidates wait for their next randomized timeout and start a new term.

## Log Replication & Commit Safety

Once elected, the leader accepts client commands, appends each command as a new entry in its log, and sends `AppendEntries` RPCs in parallel to all followers.

- Each log entry stores the command, the `term` when it was received, and its `index`.
- An entry is considered **committed** once the leader has replicated it to a **majority** (quorum: `floor(N / 2) + 1`) of servers.
- The leader advances its `commitIndex` and applies committed entries to its local state machine, then notifies followers of the updated `leaderCommit` in subsequent `AppendEntries` heartbeats so they can apply the entries in order.
- If a follower's log diverges from the leader's log, the leader decrements `nextIndex` for that follower until it finds the last matching entry and overwrites any conflicting uncommitted entries.

## Heartbeats & Term Monotonicity

Every RPC in Raft includes the sender's `currentTerm`. If a server receives a request or response with a higher term than its own, it immediately updates its `currentTerm` and reverts to the **Follower** state. This ensures stale leaders (for example, after a network partition heals) step down cleanly without corrupting committed state.
