\set ON_ERROR_STOP on

-- Append only public numeric MINI aggregates. Preserve view grants and column order.
BEGIN;
SET LOCAL lock_timeout = '5s';

CREATE OR REPLACE VIEW control_plane.dashboard_current_evaluation WITH (security_barrier='true') AS
 SELECT c.netuid,
    c.chain_generation,
    c.name AS competition,
    SUBSTRING(encode(public.digest((e.upload_id)::text, 'sha256'::text), 'hex'::text) FROM 1 FOR 16) AS challenge_id,
    r.hotkey,
    identity.coldkey,
    r.uid,
        CASE e.state
            WHEN 'claimed'::text THEN 'preparing'::text
            ELSE 'evaluating'::text
        END AS stage,
    (e.progress_summary ->> 'phase'::text) AS progress_phase,
    COALESCE(e.progress_summary ->> 'completed_sequences'::text, e.progress_summary ->> 'done'::text, '0'::text) AS completed_sequences,
    COALESCE(e.progress_summary ->> 'requested_sequences'::text, e.progress_summary ->> 'total'::text, e.request_payload #>> '{limits,n}'::text[], '0'::text) AS requested_sequences,
    COALESCE(e.progress_summary ->> 'percent'::text,
        CASE
            WHEN COALESCE((e.progress_summary ->> 'requested_sequences'::text)::numeric, (e.progress_summary ->> 'total'::text)::numeric, (e.request_payload #>> '{limits,n}'::text[])::numeric, 0::numeric) > 0::numeric
            THEN ((COALESCE((e.progress_summary ->> 'completed_sequences'::text)::numeric, (e.progress_summary ->> 'done'::text)::numeric, 0::numeric) * 100::numeric) / COALESCE((e.progress_summary ->> 'requested_sequences'::text)::numeric, (e.progress_summary ->> 'total'::text)::numeric, (e.request_payload #>> '{limits,n}'::text[])::numeric))::text
            ELSE '0'::text
        END) AS percent,
    COALESCE(e.progress_summary ->> 'elapsed_seconds'::text, GREATEST(EXTRACT(epoch FROM (e.heartbeat_at - e.started_at)), 0::numeric)::text, '0'::text) AS elapsed_seconds,
    COALESCE(e.progress_summary ->> 'early_stopped'::text, 'false'::text) AS early_stopped,
    e.policy_version,
    e.dataset_version,
    e.started_at,
    e.heartbeat_at AS last_progress_at,
    (e.progress_summary ->> 'provisional_mu_hat'::text) AS provisional_mu_hat,
    (e.progress_summary ->> 'provisional_lcb'::text) AS provisional_lcb,
    (e.progress_summary ->> 'provisional_n_sequences'::text) AS provisional_n_sequences,
    (e.progress_summary ->> 'provisional_n_bootstrap'::text) AS provisional_n_bootstrap,
    (e.request_payload #>> '{limits,delta_threshold}'::text[]) AS delta_threshold,
    (SELECT jsonb_object_agg(metric.key, metric.value)
       FROM jsonb_each(CASE WHEN jsonb_typeof(e.progress_summary -> 'mini_progress') = 'object'
                           THEN e.progress_summary -> 'mini_progress' ELSE '{}'::jsonb END) metric
      WHERE jsonb_typeof(metric.value) = 'number'
        AND metric.key IN ('paired_tokens', 'target_tokens', 'wins', 'ties', 'checkpoint_documents',
                           'horizon_documents', 'bootstraps', 'threshold', 'horizon_mu_hat',
                           'horizon_lcb', 'raw_mu_hat', 'raw_lcb')) AS mini_progress
   FROM ((((control_plane.evaluations e
     JOIN control_plane.uploads u ON ((u.upload_id = e.upload_id)))
     JOIN control_plane.registrations r ON ((r.registration_id = u.registration_id)))
     JOIN control_plane.competitions c ON ((c.competition_id = e.competition_id)))
     LEFT JOIN LATERAL ( SELECT assignment.coldkey
           FROM (control_plane.metagraph_snapshots snapshot
             JOIN control_plane.metagraph_uid_assignments assignment ON ((assignment.snapshot_id = snapshot.snapshot_id)))
          WHERE ((snapshot.netuid = r.netuid) AND (snapshot.chain_generation = r.chain_generation) AND (assignment.hotkey = r.hotkey) AND snapshot.is_complete)
          ORDER BY snapshot.finalized_block DESC
         LIMIT 1) identity ON (true))
  WHERE (e.state = ANY (ARRAY['claimed'::text, 'evaluating'::text]));

COMMIT;
