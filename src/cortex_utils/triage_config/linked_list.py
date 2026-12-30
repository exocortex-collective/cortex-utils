"""Read triage rules in order from their linked list (next_rule_id pointers)."""

from typing import Any

import psycopg2


def traverse_chain(cursor: psycopg2.extensions.cursor, chain_id: int) -> list[dict[str, Any]]:
    """Traverse linked list to get rules in order.

    Args:
        cursor: Database cursor
        chain_id: Chain ID to traverse

    Returns:
        List of rule dicts in order (position 0 = head)

    Uses recursive CTE to follow next_rule_id pointers from head to tail.
    """
    cursor.execute(
        """
        WITH RECURSIVE chain_walk AS (
            -- Base: find head (prev_rule_id IS NULL)
            SELECT
                r.*,
                0 AS position
            FROM triage_rules r
            WHERE r.chain_id = %s AND r.prev_rule_id IS NULL

            UNION ALL

            -- Recursive: follow next_rule_id
            SELECT
                r.*,
                cw.position + 1
            FROM triage_rules r
            JOIN chain_walk cw ON r.id = cw.next_rule_id
        )
        SELECT
            id,
            chain_id,
            config_version,
            prev_rule_id,
            next_rule_id,
            match_condition,
            variables,
            action,
            jump_to_chain,
            return_to_parent,
            llm_config,
            routes,
            rule_name,
            description,
            row_version,
            position
        FROM chain_walk
        ORDER BY position
        """,
        (chain_id,),
    )

    rules = []
    for row in cursor.fetchall():
        (
            rule_id,
            chain_id,
            config_version,
            prev_rule_id,
            next_rule_id,
            match_condition,
            variables,
            action,
            jump_to_chain,
            return_to_parent,
            llm_config,
            routes,
            rule_name,
            description,
            row_version,
            position,
        ) = row

        rules.append(
            {
                "id": rule_id,
                "chain_id": chain_id,
                "config_version": config_version,
                "prev_rule_id": prev_rule_id,
                "next_rule_id": next_rule_id,
                "match_condition": match_condition,
                "variables": variables,
                "action": action,
                "jump_to_chain": jump_to_chain,
                "return_to_parent": return_to_parent,
                "llm_config": llm_config,
                "routes": routes,
                "rule_name": rule_name,
                "description": description,
                "row_version": row_version,
                "position": position,
            }
        )

    return rules
