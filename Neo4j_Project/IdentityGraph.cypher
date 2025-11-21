// =============================================
// Mini Identity Knowledge Graph for Prachi
// Neo4j Hands-on Project
// =============================================

// Clear existing data (Optional - be careful with this in real databases)
// MATCH (n) DETACH DELETE n;

-- Step ①: Create the main Identity Node
CREATE (:Identity {name: 'Prachi'});

-- Step ②: Create Identity States
CREATE (:State {name: 'Focused'}),
       (:State {name: 'Creative'}),
       (:State {name: 'Confident'}),
       (:State {name: 'Observer'});

-- Step ③: Link ALL States to the Identity
MATCH (i:Identity {name: 'Prachi'}), (s:State)
CREATE (i)-[:HAS_STATE]->(s);

-- Step ④: Add Triggers that cause state changes
CREATE (:Trigger {name: 'Morning Meditation'}),
       (:Trigger {name: 'Stress'}),
       (:Trigger {name: 'New Idea'});

-- Step ⑤: Connect specific Triggers to States they activate
MATCH (s:State {name: 'Focused'}), (t:Trigger {name: 'Morning Meditation'})
CREATE (t)-[:ACTIVATES]->(s);

-- Bonus: Add more trigger connections
MATCH (s:State {name: 'Creative'}), (t:Trigger {name: 'New Idea'})
CREATE (t)-[:ACTIVATES]->(s);

MATCH (s:State {name: 'Observer'}), (t:Trigger {name: 'Stress'})
CREATE (t)-[:ACTIVATES]->(s);

-- =============================================
-- VIEW YOUR GRAPH: Run this after creating everything
-- =============================================
MATCH (n) RETURN n;