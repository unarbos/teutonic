BEGIN;
SET LOCAL lock_timeout = '5s';

CREATE OR REPLACE VIEW control_plane.dashboard_competitions WITH (security_barrier=true) AS
SELECT c.netuid, c.chain_generation, c.name AS competition, c.competition_key,
       main.name AS main_competition, c.current_reign_id IS NOT NULL AS has_king,
       ec.config_version, ec.eval_n, ec.delta_threshold,
       c.active, main.reward_transition,
       COALESCE((ec.long_documents->>'token_budget')::bigint, 0) AS document_tokens,
       CASE WHEN starting.reign_id IS NOT NULL THEN jsonb_build_object(
           'reign_id', starting.reign_id, 'reign_number', starting.reign_number,
           'model_digest', starting.model_digest, 'model_reference', starting.public_prefix,
           'model_repo', starting_upload.model_name, 'uid', starting.uid, 'hotkey', starting.hotkey,
           'coldkey', (
               SELECT assignment.coldkey
                 FROM control_plane.metagraph_uid_assignments assignment
                WHERE assignment.uid = starting.uid AND assignment.hotkey = starting.hotkey
                  AND assignment.snapshot_id = (
                    SELECT snapshot.snapshot_id
                      FROM control_plane.metagraph_snapshots snapshot
                     WHERE snapshot.netuid = c.netuid AND snapshot.chain_generation = c.chain_generation
                       AND snapshot.is_complete AND snapshot.finalized_block <= starting.crowned_finalized_block
                     ORDER BY snapshot.finalized_block DESC
                     LIMIT 1
                )
           )
       ) END AS starting_king
  FROM control_plane.competitions c
  JOIN control_plane.competitions main ON main.competition_id=COALESCE(c.main_competition_id,c.competition_id)
  JOIN control_plane.evaluation_configs ec ON ec.competition_id=c.competition_id AND ec.active
  LEFT JOIN control_plane.king_reigns starting ON starting.reign_id=c.starting_reign_id
  LEFT JOIN control_plane.uploads starting_upload ON starting_upload.upload_id=starting.accepted_upload_id;

COMMIT;
