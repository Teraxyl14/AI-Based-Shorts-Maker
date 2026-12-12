import { test, expect } from '@playwright/test';

const RUN_LIVE_E2E = process.env.AETHER_RUN_LIVE_E2E === '1';

test.describe('Project Aether — Black-Box Connected Frontend & Backend Acceptance', () => {
  test('AC-FE-01: Root page renders on 127.0.0.1:8888 with zero console, page, or 5xx errors', async ({ page }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const serverErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));
    page.on('response', (res) => {
      if (res.status() >= 500) {
        serverErrors.push(`${res.status()} ${res.url()}`);
      }
    });

    const resp = await page.goto('/');
    expect(resp?.status()).toBe(200);
    await page.waitForLoadState('networkidle');
    await expect(page).toHaveTitle(/Project Aether/);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(serverErrors).toEqual([]);
  });

  test('AC-DIV1-01: Division 1 AI Story Studio selectors, custom style input, and generative API contracts', async ({ page, request }) => {
    await page.goto('/');
    await page.waitForLoadState('networkidle');

    await page.locator('#tabStoryBtn').click();
    await expect(page.locator('#storyTab')).toBeVisible();

    // Required Division 1 selectors
    const topicInput = page.locator('#storyTopicInput');
    const styleInput = page.locator('#storyStyleInput');
    const genreChips = page.locator('#genreChipGroup');
    const generateBtn = page.locator('#btnGenerateStory');
    const beatList = page.locator('#storyboardBeatList');
    const narrativeGallery = page.locator('#narrativeVideosGallery');
    const playerModal = page.locator('#playerModal');

    await expect(topicInput).toBeVisible();
    await expect(styleInput).toBeVisible();
    await expect(genreChips).toBeVisible();
    await expect(generateBtn).toBeVisible();
    await expect(beatList).toBeAttached();
    await expect(narrativeGallery).toBeVisible();
    await expect(playerModal).toBeAttached();

    // Arbitrary custom style entry + preset chip interaction
    await topicInput.fill('A clockwork lighthouse keeper rescuing a drifting airship in a storm');
    await styleInput.fill('1990s Studio Ghibli watercolor with warm lantern glow');
    await expect(styleInput).toHaveValue('1990s Studio Ghibli watercolor with warm lantern glow');

    // Generative status & videos endpoints
    const statusRes = await request.get('/api/generative/status');
    expect(statusRes.ok()).toBeTruthy();
    const statusJson = await statusRes.json();
    expect(statusJson).toHaveProperty('status');

    const videosRes = await request.get('/api/generative/videos');
    expect(videosRes.ok()).toBeTruthy();
    const videosJson = await videosRes.json();
    expect(Array.isArray(videosJson.videos)).toBeTruthy();
    expect(typeof videosJson.count).toBe('number');

    // Verify Range 206 streaming on an existing narrative video if present
    if (videosJson.videos.length > 0) {
      const firstVideo = videosJson.videos[0];
      expect(firstVideo).toHaveProperty('video_url');
      const rangeRes = await request.get(firstVideo.video_url, {
        headers: { Range: 'bytes=0-1023' },
      });
      expect(rangeRes.status()).toBe(206);
      expect((await rangeRes.body()).byteLength).toBe(1024);
    }
  });

  test('AC-DIV2-01: Division 2 UI selectors, API contracts, AUTO mode, and HTTP 206 Range playback', async ({ page, request }) => {
    await page.goto('/');
    await page.waitForLoadState('networkidle');

    await expect(page.locator('#studioTab')).toBeVisible();
    await expect(page.locator('#videoContainer')).toBeVisible();
    await expect(page.locator('#shortsGallery')).toBeVisible();
    await expect(page.locator('#modeChip3Zone')).toBeVisible();
    await expect(page.locator('#modeChipPan')).toBeVisible();
    await expect(page.locator('#modeChipSquare')).toBeVisible();

    // Verify /api/status schema
    const statusRes = await request.get('/api/status');
    expect(statusRes.ok()).toBeTruthy();
    const statusData = await statusRes.json();
    expect(statusData).toHaveProperty('status');
    expect(statusData).toHaveProperty('current_stage');
    expect(statusData).toHaveProperty('active_clip_index');
    expect(statusData).toHaveProperty('total_clips');
    expect(statusData).toHaveProperty('gpu');

    // Verify /api/videos returns input videos including test_video.mp4
    const videosRes = await request.get('/api/videos');
    expect(videosRes.ok()).toBeTruthy();
    const videosData = await videosRes.json();
    expect(Array.isArray(videosData.videos)).toBeTruthy();
    const names = videosData.videos.map((v: { filename: string }) => v.filename);
    expect(names).toContain('test_video.mp4');

    // Verify /api/shorts schema & HTTP 206 Range streaming
    const shortsRes = await request.get('/api/shorts');
    expect(shortsRes.ok()).toBeTruthy();
    const shortsData = await shortsRes.json();
    expect(Array.isArray(shortsData.shorts)).toBeTruthy();

    if (shortsData.shorts.length > 0) {
      const sample = shortsData.shorts[0];
      expect(sample).toHaveProperty('video_url');
      expect(sample).toHaveProperty('source_filename');
      expect(sample).toHaveProperty('resolution');
      expect(sample).toHaveProperty('duration_seconds');

      const rangeRes = await request.get(sample.video_url, {
        headers: { Range: 'bytes=0-1023' },
      });
      expect(rangeRes.status()).toBe(206);
      expect(rangeRes.headers()['accept-ranges']).toBe('bytes');
      expect((await rangeRes.body()).byteLength).toBe(1024);

      // Verify clicking a short card opens #playerModal with video element source
      const firstPlayable = page.locator('#shortsGallery .short-card, #shortsGallery video, #shortsGallery [onclick*="openPlayer"]').first();
      if (await firstPlayable.count()) {
        await firstPlayable.click();
        await expect(page.locator('#playerModal')).toHaveClass(/open/);
        await page.keyboard.press('Escape');
      }
    }

    // Verify POST /api/ingest fails cleanly on non-existent video instead of returning 200
    const badIngest = await request.post('/api/ingest', {
      data: { video_name: '__nonexistent_video_for_test__.mp4', framing_mode: 'AUTO' },
    });
    expect(badIngest.ok()).toBeFalsy();
  });

  test('AC-LIVE-01: End-to-end Division 1 generation + playback (opt-in AETHER_RUN_LIVE_E2E=1)', async ({ page, request }) => {
    test.skip(!RUN_LIVE_E2E, 'Set AETHER_RUN_LIVE_E2E=1 to execute live GPU E2E generation');
    test.setTimeout(25 * 60 * 1000);

    await page.goto('/');
    await page.waitForLoadState('networkidle');
    await page.locator('#tabStoryBtn').click();

    const customStyle = 'Gritty 16mm neo-noir documentary with rain-slicked sodium streetlights';
    await page.locator('#storyTopicInput').fill('An archivist discovering an erased signal broadcast from an abandoned subway station');
    await page.locator('#storyStyleInput').fill(customStyle);
    await page.locator('#btnGenerateStory').click();

    await expect(page.locator('#storyboardCard')).toBeVisible();

    // Poll /api/generative/status until completed or failed
    let finalStatus: Record<string, any> | null = null;
    for (let i = 0; i < 240; i++) {
      await page.waitForTimeout(5000);
      const res = await request.get('/api/generative/status');
      expect(res.ok()).toBeTruthy();
      const body = await res.json();
      if (body.status === 'completed') {
        finalStatus = body;
        break;
      }
      if (body.status === 'failed' || body.status === 'error') {
        throw new Error(`Division 1 generation failed: ${JSON.stringify(body)}`);
      }
    }
    expect(finalStatus).not.toBeNull();
    expect(finalStatus?.video_url).toBeTruthy();

    // Storyboard beats rendered
    await expect(page.locator('#storyboardBeatList')).not.toBeEmpty();

    // Verify HTTP 206 streaming on generated output
    const rangeRes = await request.get(finalStatus!.video_url, {
      headers: { Range: 'bytes=0-2047' },
    });
    expect(rangeRes.status()).toBe(206);
    expect((await rangeRes.body()).byteLength).toBe(2048);

    // Verify gallery lists the generated video
    const videosRes = await request.get('/api/generative/videos');
    expect(videosRes.ok()).toBeTruthy();
    const videosData = await videosRes.json();
    expect(videosData.videos.some((v: { job_id: string }) => v.job_id === finalStatus?.job_id)).toBeTruthy();
  });

  test('AC-LIVE-02: End-to-end Division 2 ingest of test_video.mp4 with AUTO framing + 206 playback (opt-in AETHER_RUN_LIVE_E2E=1)', async ({ page, request }) => {
    test.skip(!RUN_LIVE_E2E, 'Set AETHER_RUN_LIVE_E2E=1 to execute live GPU E2E extraction');
    test.setTimeout(20 * 60 * 1000);

    await page.goto('/');
    await page.waitForLoadState('networkidle');

    const ingestRes = await request.post('/api/ingest', {
      data: {
        video_name: 'test_video.mp4',
        target_shorts_count: 4,
        framing_mode: 'AUTO',
        whisper_language: 'auto',
      },
    });
    expect(ingestRes.ok()).toBeTruthy();

    let completed = false;
    for (let i = 0; i < 180; i++) {
      await page.waitForTimeout(5000);
      const stRes = await request.get('/api/status');
      expect(stRes.ok()).toBeTruthy();
      const st = await stRes.json();
      if (st.status === 'completed' || st.current_stage === 'COMPLETED') {
        completed = true;
        break;
      }
      if (st.status === 'failed' || st.status === 'error') {
        throw new Error(`Division 2 ingest failed: ${JSON.stringify(st)}`);
      }
    }
    expect(completed).toBeTruthy();

    const shortsRes = await request.get('/api/shorts');
    expect(shortsRes.ok()).toBeTruthy();
    const shortsJson = await shortsRes.json();
    const testVideoShorts = shortsJson.shorts.filter(
      (s: { source_filename?: string }) => s.source_filename === 'test_video.mp4'
    );
    expect(testVideoShorts.length).toBeGreaterThanOrEqual(4);

    const rangeRes = await request.get(testVideoShorts[0].video_url, {
      headers: { Range: 'bytes=0-2047' },
    });
    expect(rangeRes.status()).toBe(206);
    expect((await rangeRes.body()).byteLength).toBe(2048);
  });
});
