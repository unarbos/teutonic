-- Executed by prepare_mini_shared.py after digest verification on R2.
-- The caller supplies parameterized settings in the same transaction.
CREATE TABLE IF NOT EXISTS control_plane.mini_dataset_definitions (
    competition_id uuid NOT NULL REFERENCES control_plane.competitions(competition_id),
    manifest_sha256 text NOT NULL CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    manifest_url text NOT NULL CHECK (manifest_url =
        's3://dataset/teutonic-text/splits/mini-shared/' || manifest_sha256 || '.json'),
    manifest_json jsonb NOT NULL CHECK (
        manifest_json ?& ARRAY['format','channel_ids'] AND
        manifest_json->>'format' = 'teutonic-mini-shared-mix-v1' AND
        manifest_json->'channel_ids' = '[1,2,3,4]'::jsonb),
    PRIMARY KEY (competition_id, manifest_sha256)
);
GRANT SELECT ON control_plane.mini_dataset_definitions TO teutonic_validator, teutonic_auditor;

DO $stage$
DECLARE
    parent_id uuid;
    manifest jsonb := current_setting('teutonic_stage.manifest')::jsonb;
    sha text := current_setting('teutonic_stage.sha');
    url text := 's3://dataset/teutonic-text/splits/mini-shared/' || sha || '.json';
BEGIN
    SELECT c.competition_id INTO STRICT parent_id
    FROM control_plane.competitions c
    JOIN control_plane.evaluation_configs ec USING (competition_id)
    JOIN control_plane.dataset_manifests dm USING (evaluation_config_id)
    WHERE c.netuid = current_setting('teutonic_stage.netuid')::integer
      AND c.chain_generation = current_setting('teutonic_stage.generation')
      AND c.competition_key = 'main4' AND c.active AND ec.active
      AND dm.manifest_sha256 = manifest->'parent_mix'->>'sha256'
      AND dm.manifest_url = 's3://dataset/' || (manifest->'parent_mix'->>'key')
      AND dm.manifest_json->'dataset' = manifest->'dataset'
      AND dm.manifest_json->'sampling' = manifest->'sampling'
    FOR SHARE OF c, ec, dm;

    INSERT INTO control_plane.mini_dataset_definitions
    VALUES (parent_id, sha, url, manifest)
    ON CONFLICT (competition_id, manifest_sha256) DO NOTHING;
    IF NOT EXISTS (SELECT FROM control_plane.mini_dataset_definitions d
                   WHERE d.competition_id=parent_id AND d.manifest_sha256=sha
                     AND d.manifest_url=url AND d.manifest_json=manifest) THEN
        RAISE EXCEPTION 'Conflicting staged mini dataset definition';
    END IF;
END
$stage$;
