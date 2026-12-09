import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from neo4j import Driver

from .llm import JsonChatClient
from .models import Chunk, GraphFact
from .query import CatalogIntent, detect_catalog_intent
from .store import Store
from .text import normalize


@dataclass
class Entity:
    kind: str
    name: str
    properties: dict[str, Any]
    source_chunk_id: str

    @property
    def id(self) -> str:
        return stable_id(self.kind, self.name)


@dataclass
class Relation:
    source: Entity
    target: Entity
    kind: str
    source_chunk_id: str


class GraphRepository(Protocol):
    def clear(self) -> None: ...
    def upsert_entity(self, entity: Entity) -> None: ...
    def upsert_relation(self, relation: Relation) -> None: ...
    def search(self, question: str) -> list[GraphFact]: ...
    def counts(self) -> tuple[int, int]: ...


def stable_id(kind: str, name: str) -> str:
    return hashlib.sha256(f"{kind}:{normalize(name)}".encode()).hexdigest()[:20]


def iso_date(value: str) -> str:
    value = value.strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Data inválida: {value}")


def display_date(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%d").strftime("%d/%m/%Y")


def temporal_facts(
    contracts: list[dict[str, Any]],
    supplier: dict[str, Any],
    policy: dict[str, Any],
    question: str,
) -> list[GraphFact]:
    normalized_question = normalize(question)
    after = any(word in normalized_question for word in ("depois", "apos", "posterior"))
    before = any(word in normalized_question for word in ("antes", "anterior"))
    facts = []
    policy_date = policy["properties"].get("effective_date")
    for contract in contracts:
        signed_date = contract["properties"].get("signed_date")
        if not signed_date:
            continue
        if policy_date and after and signed_date <= policy_date:
            continue
        if policy_date and before and signed_date >= policy_date:
            continue
        text = (
            f"O contrato {contract['name']}, do fornecedor {supplier['name']}, "
            f"foi assinado em {display_date(signed_date)}"
        )
        if policy_date:
            text += f"; a {policy['name']} entrou em vigor em {display_date(policy_date)}"
        text += "."
        sources = list(dict.fromkeys([contract["source_chunk_id"], policy["source_chunk_id"]]))
        facts.append(
            GraphFact(text=text, source_chunk_ids=sources, relationship="contract_temporal_filter")
        )
    return facts


NUMBER_WORDS = {
    0: "zero",
    1: "um",
    2: "dois",
    3: "três",
    4: "quatro",
    5: "cinco",
    6: "seis",
    7: "sete",
    8: "oito",
    9: "nove",
    10: "dez",
}


def human_list(values: list[str]) -> str:
    if len(values) < 2:
        return "".join(values)
    return f"{', '.join(values[:-1])} e {values[-1]}"


def counted_noun(count: int, singular: str, plural: str) -> str:
    number = NUMBER_WORDS.get(count, str(count))
    if count == 1 and singular == "política":
        number = "uma"
    return f"{number} {singular if count == 1 else plural}"


def supplier_catalog_facts(rows: list[Any], intent: CatalogIntent) -> list[GraphFact]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        group = grouped.setdefault(
            row["supplier_name"],
            {"source": row["supplier_source"], "contracts": [], "sources": []},
        )
        if row["contract_name"]:
            contract = (row["contract_name"], row["relation_source"])
            if contract not in group["contracts"]:
                group["contracts"].append(contract)
        for source in (row["supplier_source"], row["relation_source"]):
            if source and source not in group["sources"]:
                group["sources"].append(source)
    if intent.count:
        sources = [source for group in grouped.values() for source in group["sources"]]
        return [
            GraphFact(
                text=(
                    f"Há {counted_noun(len(grouped), 'fornecedor', 'fornecedores')} "
                    f"cadastrados: {human_list(sorted(grouped))}."
                ),
                source_chunk_ids=list(dict.fromkeys(sources)),
                relationship=intent.relationship,
            )
        ]
    facts = []
    for name, group in sorted(grouped.items()):
        contracts = [contract_name for contract_name, _ in group["contracts"]]
        text = (
            f"O fornecedor {name} está associado aos contratos {human_list(contracts)}."
            if contracts
            else f"Fornecedor cadastrado: {name}."
        )
        facts.append(
            GraphFact(
                text=text,
                source_chunk_ids=group["sources"],
                relationship=intent.relationship,
            )
        )
    return facts


def policy_catalog_facts(nodes: list[dict[str, Any]], intent: CatalogIntent) -> list[GraphFact]:
    nodes = sorted(nodes, key=lambda node: node["name"])
    if intent.count:
        return [
            GraphFact(
                text=(
                    f"Há {counted_noun(len(nodes), 'política', 'políticas')} "
                    f"cadastradas: {human_list([node['name'] for node in nodes])}."
                ),
                source_chunk_ids=[node["source_chunk_id"] for node in nodes],
                relationship=intent.relationship,
            )
        ]
    facts = []
    for node in nodes:
        effective = node["properties"].get("effective_date")
        text = f"Política cadastrada: {node['name']}"
        text += f", em vigor desde {display_date(effective)}." if effective else "."
        facts.append(
            GraphFact(
                text=text,
                source_chunk_ids=[node["source_chunk_id"]],
                relationship=intent.relationship,
            )
        )
    return facts


class SQLiteGraphRepository:
    def __init__(self, store: Store) -> None:
        self.store = store

    def clear(self) -> None:
        with self.store.connect() as connection:
            connection.execute("DELETE FROM edges")
            connection.execute("DELETE FROM nodes")

    def upsert_entity(self, entity: Entity) -> None:
        self.store.add_node(
            entity.id,
            entity.kind,
            entity.name,
            normalize(entity.name),
            entity.properties,
            entity.source_chunk_id,
        )

    def upsert_relation(self, relation: Relation) -> None:
        edge_id = stable_id(relation.kind, f"{relation.source.id}:{relation.target.id}")
        self.store.add_edge(
            edge_id,
            relation.source.id,
            relation.target.id,
            relation.kind,
            {},
            relation.source_chunk_id,
        )

    def counts(self) -> tuple[int, int]:
        with self.store.connect() as connection:
            nodes = connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            edges = connection.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        return nodes, edges

    def _catalog(self, intent: CatalogIntent) -> list[GraphFact]:
        with self.store.connect() as connection:
            if intent.entity_kind == "Supplier":
                rows = connection.execute(
                    """SELECT s.name AS supplier_name, s.source_chunk_id AS supplier_source,
                              c.name AS contract_name, e.source_chunk_id AS relation_source
                       FROM nodes s
                       LEFT JOIN edges e ON e.target_id = s.id AND e.kind = 'SIGNED_BY'
                       LEFT JOIN nodes c ON c.id = e.source_id
                       WHERE s.kind = 'Supplier'
                       ORDER BY s.name, c.name"""
                ).fetchall()
                return supplier_catalog_facts(rows, intent)
            if intent.entity_kind == "Policy":
                rows = connection.execute(
                    "SELECT * FROM nodes WHERE kind = 'Policy' ORDER BY name"
                ).fetchall()
                return policy_catalog_facts([node_dict(row) for row in rows], intent)

            rows = connection.execute(
                "SELECT * FROM nodes WHERE kind = 'Contract' ORDER BY name"
            ).fetchall()
            if intent.count:
                return [
                    GraphFact(
                        text=(
                            f"Há {counted_noun(len(rows), 'contrato', 'contratos')} "
                            f"cadastrados: {human_list([row['name'] for row in rows])}."
                        ),
                        source_chunk_ids=[row["source_chunk_id"] for row in rows],
                        relationship=intent.relationship,
                    )
                ]
            rows = connection.execute(
                """SELECT c.*, s.name AS supplier_name, s.source_chunk_id AS supplier_source,
                          p.name AS policy_name, p.properties AS policy_properties,
                          p.source_chunk_id AS policy_source
                   FROM nodes c
                   JOIN edges se ON se.source_id = c.id AND se.kind = 'SIGNED_BY'
                   JOIN nodes s ON s.id = se.target_id
                   JOIN edges pe ON pe.source_id = c.id AND pe.kind = 'GOVERNED_BY'
                   JOIN nodes p ON p.id = pe.target_id
                   WHERE c.kind = 'Contract'
                   ORDER BY c.name"""
            ).fetchall()
            facts = []
            for row in rows:
                supplier = {
                    "name": row["supplier_name"],
                    "source_chunk_id": row["supplier_source"],
                }
                policy = {
                    "name": row["policy_name"],
                    "properties": json.loads(row["policy_properties"]),
                    "source_chunk_id": row["policy_source"],
                }
                facts.extend(temporal_facts([node_dict(row)], supplier, policy, ""))
            return [fact.model_copy(update={"relationship": intent.relationship}) for fact in facts]

    def search(self, question: str) -> list[GraphFact]:
        normalized_question = normalize(question)
        intent = detect_catalog_intent(question)
        with self.store.connect() as connection:
            rows = connection.execute("SELECT * FROM nodes").fetchall()
            matched = [
                row
                for row in rows
                if len(row["normalized_name"]) > 3 and row["normalized_name"] in normalized_question
            ]
            if not matched and intent:
                return self._catalog(intent)
            suppliers = [row for row in matched if row["kind"] == "Supplier"]
            policies = [row for row in matched if row["kind"] == "Policy"]
            if not suppliers and not (policies and "contrat" in normalized_question):
                return []
            filters: list[str] = []
            params: list[str] = []
            if suppliers:
                filters.append("s.id = ?")
                params.append(suppliers[0]["id"])
            if policies:
                filters.append("p.id = ?")
                params.append(policies[0]["id"])
            where = " AND ".join(filters)
            contracts = connection.execute(
                f"""SELECT DISTINCT c.* FROM nodes c
                    JOIN edges se ON se.source_id = c.id AND se.kind = 'SIGNED_BY'
                    JOIN nodes s ON s.id = se.target_id
                    LEFT JOIN edges pe ON pe.source_id = c.id AND pe.kind = 'GOVERNED_BY'
                    LEFT JOIN nodes p ON p.id = pe.target_id
                    WHERE c.kind = 'Contract' AND {where}""",
                params,
            ).fetchall()
            policy = policies[0] if policies else None
            supplier = suppliers[0] if suppliers else None
            facts: list[GraphFact] = []
            for contract in contracts:
                contract_dict = node_dict(contract)
                related_policy = policy
                related_supplier = supplier
                if not related_policy:
                    related_policy = connection.execute(
                        """SELECT p.* FROM nodes p JOIN edges e ON e.target_id = p.id
                           WHERE e.source_id = ? AND e.kind = 'GOVERNED_BY'""",
                        (contract["id"],),
                    ).fetchone()
                if not related_supplier:
                    related_supplier = connection.execute(
                        """SELECT s.* FROM nodes s JOIN edges e ON e.target_id = s.id
                           WHERE e.source_id = ? AND e.kind = 'SIGNED_BY'""",
                        (contract["id"],),
                    ).fetchone()
                if related_policy and related_supplier:
                    facts.extend(
                        temporal_facts(
                            [contract_dict],
                            node_dict(related_supplier),
                            node_dict(related_policy),
                            question,
                        )
                    )
            return facts

    def _neighbors(self, matched: list[Any]) -> list[GraphFact]:
        facts = []
        with self.store.connect() as connection:
            for node in matched[:3]:
                rows = connection.execute(
                    """SELECT n.name AS source_name, n.kind AS source_kind,
                       m.name AS target_name, m.kind AS target_kind, e.kind AS relation,
                       e.source_chunk_id FROM edges e
                       JOIN nodes n ON n.id = e.source_id JOIN nodes m ON m.id = e.target_id
                       WHERE e.source_id = ? OR e.target_id = ? LIMIT 10""",
                    (node["id"], node["id"]),
                ).fetchall()
                for row in rows:
                    text = f"{row['source_name']} — {row['relation']} — {row['target_name']}."
                    facts.append(
                        GraphFact(
                            text=text,
                            source_chunk_ids=[row["source_chunk_id"]],
                            relationship=row["relation"],
                        )
                    )
        return facts


def node_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "name": row["name"],
        "properties": json.loads(row["properties"]),
        "source_chunk_id": row["source_chunk_id"],
    }


class Neo4jGraphRepository:
    def __init__(self, driver: Driver) -> None:
        self.driver = driver

    def clear(self) -> None:
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n").consume()

    def upsert_entity(self, entity: Entity) -> None:
        with self.driver.session() as session:
            session.run(
                """MERGE (n:Entity {id: $id})
                   SET n.kind = $kind, n.name = $name, n.normalized_name = $normalized,
                       n.properties = $properties, n.source_chunk_id = $source""",
                id=entity.id,
                kind=entity.kind,
                name=entity.name,
                normalized=normalize(entity.name),
                properties=json.dumps(entity.properties),
                source=entity.source_chunk_id,
            ).consume()

    def upsert_relation(self, relation: Relation) -> None:
        edge_id = stable_id(relation.kind, f"{relation.source.id}:{relation.target.id}")
        with self.driver.session() as session:
            session.run(
                """MATCH (a:Entity {id: $source}), (b:Entity {id: $target})
                   MERGE (a)-[r:RELATES {id: $id}]->(b)
                   SET r.kind = $kind, r.source_chunk_id = $source_chunk""",
                source=relation.source.id,
                target=relation.target.id,
                id=edge_id,
                kind=relation.kind,
                source_chunk=relation.source_chunk_id,
            ).consume()

    def counts(self) -> tuple[int, int]:
        with self.driver.session() as session:
            nodes = session.run("MATCH (n:Entity) RETURN count(n) AS count").single()["count"]
            edges = session.run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS count").single()[
                "count"
            ]
        return nodes, edges

    def _catalog(self, intent: CatalogIntent, nodes: list[dict[str, Any]]) -> list[GraphFact]:
        if intent.entity_kind == "Supplier":
            with self.driver.session() as session:
                rows = [
                    record.data()
                    for record in session.run(
                        """MATCH (s:Entity {kind: 'Supplier'})
                           OPTIONAL MATCH (c:Entity)-[e:RELATES {kind: 'SIGNED_BY'}]->(s)
                           RETURN s.name AS supplier_name,
                                  s.source_chunk_id AS supplier_source,
                                  c.name AS contract_name,
                                  e.source_chunk_id AS relation_source
                           ORDER BY s.name, c.name"""
                    )
                ]
            return supplier_catalog_facts(rows, intent)
        if intent.entity_kind == "Policy":
            policies = [
                {**node, "properties": json.loads(node["properties"])}
                for node in nodes
                if node["kind"] == "Policy"
            ]
            return policy_catalog_facts(policies, intent)

        contracts = [node for node in nodes if node["kind"] == "Contract"]
        if intent.count:
            contracts = sorted(contracts, key=lambda node: node["name"])
            return [
                GraphFact(
                    text=(
                        f"Há {counted_noun(len(contracts), 'contrato', 'contratos')} "
                        f"cadastrados: {human_list([node['name'] for node in contracts])}."
                    ),
                    source_chunk_ids=[node["source_chunk_id"] for node in contracts],
                    relationship=intent.relationship,
                )
            ]
        facts = []
        with self.driver.session() as session:
            records = session.run(
                """MATCH (c:Entity {kind: 'Contract'})-[se:RELATES]->(s:Entity),
                         (c)-[pe:RELATES]->(p:Entity)
                   WHERE se.kind = 'SIGNED_BY' AND pe.kind = 'GOVERNED_BY'
                   RETURN c.id AS id, c.kind AS kind, c.name AS name,
                          c.properties AS properties, c.source_chunk_id AS source_chunk_id,
                          s.name AS supplier_name, s.source_chunk_id AS supplier_source,
                          p.name AS policy_name, p.properties AS policy_properties,
                          p.source_chunk_id AS policy_source
                   ORDER BY c.name"""
            )
            for record in records:
                contract = {
                    "id": record["id"],
                    "kind": record["kind"],
                    "name": record["name"],
                    "properties": json.loads(record["properties"]),
                    "source_chunk_id": record["source_chunk_id"],
                }
                supplier = {
                    "name": record["supplier_name"],
                    "source_chunk_id": record["supplier_source"],
                }
                policy = {
                    "name": record["policy_name"],
                    "properties": json.loads(record["policy_properties"]),
                    "source_chunk_id": record["policy_source"],
                }
                facts.extend(temporal_facts([contract], supplier, policy, ""))
        return [fact.model_copy(update={"relationship": intent.relationship}) for fact in facts]

    def search(self, question: str) -> list[GraphFact]:
        normalized_question = normalize(question)
        intent = detect_catalog_intent(question)
        with self.driver.session() as session:
            nodes = [
                record.data()
                for record in session.run(
                    """MATCH (n:Entity)
                       RETURN n.id AS id, n.kind AS kind, n.name AS name,
                              n.normalized_name AS normalized_name,
                              n.properties AS properties,
                              n.source_chunk_id AS source_chunk_id"""
                )
            ]
        matched = [
            node
            for node in nodes
            if len(node["normalized_name"]) > 3 and node["normalized_name"] in normalized_question
        ]
        if not matched and intent:
            return self._catalog(intent, nodes)
        suppliers = [node for node in matched if node["kind"] == "Supplier"]
        policies = [node for node in matched if node["kind"] == "Policy"]
        if not suppliers and not (policies and "contrat" in normalized_question):
            return []
        for node in nodes:
            node["properties"] = json.loads(node["properties"])
        facts = []
        with self.driver.session() as session:
            for supplier in suppliers or [None]:
                for policy in policies or [None]:
                    records = session.run(
                        """MATCH (c:Entity {kind: 'Contract'})-[se:RELATES]->(s:Entity),
                                 (c)-[pe:RELATES]->(p:Entity)
                           WHERE se.kind = 'SIGNED_BY' AND pe.kind = 'GOVERNED_BY'
                             AND ($supplier = '' OR s.id = $supplier)
                             AND ($policy = '' OR p.id = $policy)
                           RETURN c.id AS id, c.kind AS kind, c.name AS name,
                                  c.properties AS properties, c.source_chunk_id AS source_chunk_id,
                                  s.name AS supplier_name, s.id AS supplier_id,
                                  s.source_chunk_id AS supplier_source,
                                  p.name AS policy_name, p.id AS policy_id,
                                  p.properties AS policy_properties,
                                  p.source_chunk_id AS policy_source""",
                        supplier=supplier["id"] if supplier else "",
                        policy=policy["id"] if policy else "",
                    )
                    for record in records:
                        contract = {
                            "id": record["id"],
                            "kind": record["kind"],
                            "name": record["name"],
                            "properties": json.loads(record["properties"]),
                            "source_chunk_id": record["source_chunk_id"],
                        }
                        actual_supplier = supplier or {
                            "name": record["supplier_name"],
                            "source_chunk_id": record["supplier_source"],
                        }
                        actual_policy = policy or {
                            "name": record["policy_name"],
                            "properties": json.loads(record["policy_properties"]),
                            "source_chunk_id": record["policy_source"],
                        }
                        facts.extend(
                            temporal_facts([contract], actual_supplier, actual_policy, question)
                        )
        unique = {(fact.text, tuple(fact.source_chunk_ids)): fact for fact in facts}
        return list(unique.values())


class GraphExtractor:
    def __init__(self, repository: GraphRepository, client: JsonChatClient | None = None) -> None:
        self.repository = repository
        self.client = client

    def build(self, chunks: list[Chunk], use_llm: bool = False) -> tuple[int, int]:
        self.repository.clear()
        for chunk in chunks:
            if use_llm:
                if not self.client:
                    raise ValueError("Cliente LLM necessário para extração do grafo")
                self._extract_llm(chunk)
            else:
                self._extract_structured(chunk)
        return self.repository.counts()

    def _extract_structured(self, chunk: Chunk) -> None:
        text = chunk.text
        contract_name = field_value(text, ("Contrato", "Contrato nº"))
        supplier_name = field_value(text, ("Fornecedor", "Contratada"))
        policy_name = field_value(text, ("Política",))
        related_policy = field_value(text, ("Política relacionada", "Políticas relacionadas"))
        signed = field_value(text, ("Data de assinatura", "Assinatura"))
        effective = field_value(text, ("Entrada em vigor", "Vigência"))
        contract = None
        if contract_name:
            properties = {"signed_date": iso_date(signed)} if signed else {}
            value = field_value(text, ("Valor anual", "Valor"))
            if value:
                properties["value"] = value
            contract = Entity("Contract", contract_name, properties, chunk.id)
            self.repository.upsert_entity(contract)
        if supplier_name:
            supplier = Entity("Supplier", supplier_name, {}, chunk.id)
            self.repository.upsert_entity(supplier)
            if contract:
                self.repository.upsert_relation(Relation(contract, supplier, "SIGNED_BY", chunk.id))
        policy = None
        if policy_name:
            properties = {"effective_date": iso_date(effective)} if effective else {}
            policy = Entity("Policy", policy_name, properties, chunk.id)
            self.repository.upsert_entity(policy)
        if contract and related_policy:
            for name in re.split(r"\s*[;,]\s*", related_policy):
                if name:
                    related = Entity("Policy", name, {}, chunk.id)
                    self.repository.upsert_entity(related)
                    self.repository.upsert_relation(
                        Relation(contract, related, "GOVERNED_BY", chunk.id)
                    )

    def _extract_llm(self, chunk: Chunk) -> None:
        system = """Extraia entidades e relações factuais do texto, sem inferências.
Use kinds Contract, Supplier, Policy, Person, Organization ou Other.
Datas devem ser ISO YYYY-MM-DD nas propriedades signed_date e effective_date quando aplicável.
Retorne {"nodes":[{"kind":"Contract","name":"...","properties":{}}],
"relationships":[{"source":"nome exato","target":"nome exato","kind":"SIGNED_BY"}]}."""
        payload = self.client.complete_json(system, chunk.text) if self.client else {}
        entities: dict[str, Entity] = {}
        for raw in payload.get("nodes", []):
            if not raw.get("name") or not raw.get("kind"):
                continue
            entity = Entity(str(raw["kind"]), str(raw["name"]), raw.get("properties", {}), chunk.id)
            entities[normalize(entity.name)] = entity
            self.repository.upsert_entity(entity)
        for raw in payload.get("relationships", []):
            source = entities.get(normalize(str(raw.get("source", ""))))
            target = entities.get(normalize(str(raw.get("target", ""))))
            if source and target and raw.get("kind"):
                self.repository.upsert_relation(
                    Relation(source, target, str(raw["kind"]), chunk.id)
                )


def field_value(text: str, labels: tuple[str, ...]) -> str:
    for label in labels:
        match = re.search(rf"(?im)^\s*(?:[-*]\s*)?{re.escape(label)}\s*:\s*([^\n|]+)", text)
        if match:
            return match.group(1).strip().rstrip(".")
    return ""
