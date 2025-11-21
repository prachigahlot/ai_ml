# Identity Knowledge Graph Project

## Project Overview
This project creates a mini knowledge graph showing how different triggers affect mental states for an individual named Prachi.

## Graph Structure
- **Identity Node**: Prachi (the central person)
- **State Nodes**: Focused, Creative, Confident, Observer (mental states)
- **Trigger Nodes**: Morning Meditation, Stress, New Idea (state activators)

## Relationships
- `(Identity)-[:HAS_STATE]->(State)` - Prachi can experience these states
- `(Trigger)-[:ACTIVATES]->(State)` - Triggers that activate specific states

## How to Run in Neo4j
1. Open Neo4j Browser
2. Copy and paste each section from `IdentityGraph.cypher` one at a time
3. Run the final `MATCH (n) RETURN n` query to see the complete graph

## Files in This Project
- `IdentityGraph.cypher` - All Cypher commands to build the graph
- `IdentityGraph_Screenshot.png` - Visual representation of the graph
- `README.md` - This documentation file