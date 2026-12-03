import { test, expect } from '@playwright/test';

test.describe('Project Aether Studio — 40-Button Universal Functionality Matrix', () => {

  test.beforeEach(async ({ page }) => {
    // Navigate to local studio server
    await page.goto('/');
    await page.waitForLoadState('networkidle');
  });

  test('TC-01: Zero unhandled console errors or script failures on page load', async ({ page }) => {
    const consoleErrors: string[] = [];
    page.on('console', msg => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', err => consoleErrors.push(err.message));

    await page.waitForLoadState('networkidle');
    expect(consoleErrors).toHaveLength(0);
  });

  test('TC-02: Header Controls — Theme toggle, HUD slide-over, Config & License modals', async ({ page }) => {
    // 1. Theme toggle: dark -> light -> dark (attribute is on <html>)
    const themeBtn = page.locator('#themeToggleBtn');
    await expect(themeBtn).toBeVisible();
    await themeBtn.click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
    await themeBtn.click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

    // 2. Mission Control HUD toggle
    const cockpitBtn = page.locator('#cockpitToggleBtn');
    const hudWindow = page.locator('#cockpitWindow');
    await cockpitBtn.click();
    await expect(hudWindow).toHaveClass(/open/);

    // Dismiss HUD via Escape key
    await page.keyboard.press('Escape');
    await expect(hudWindow).not.toHaveClass(/open/);

    // 3. Settings modal trigger & close
    await page.getByRole('button', { name: /Config/i }).click();
    const settingsModal = page.locator('#settingsModal');
    await expect(settingsModal).toHaveClass(/open/);
    await page.keyboard.press('Escape');
    await expect(settingsModal).not.toHaveClass(/open/);

    // 4. Licensing modal trigger & close
    await page.getByRole('button', { name: /Licensing/i }).click();
    const licenseModal = page.locator('#licenseModal');
    await expect(licenseModal).toHaveClass(/open/);
    await page.keyboard.press('Escape');
    await expect(licenseModal).not.toHaveClass(/open/);
  });

  test('TC-03: Multi-Spoke Navigation Tabs — Studio Core, Sourcing, Syndication, Learner', async ({ page }) => {
    const studioTab = page.locator('#studioTab');
    const sourcingTab = page.locator('#sourcingTab');
    const syndicationTab = page.locator('#syndicationTab');
    const learnerTab = page.locator('#learnerTab');

    // Sourcing Tab
    await page.locator('#tabSourcingBtn').click();
    await expect(sourcingTab).toBeVisible();
    await expect(studioTab).toBeHidden();

    // Syndication Tab
    await page.locator('#tabSyndicationBtn').click();
    await expect(syndicationTab).toBeVisible();
    await expect(sourcingTab).toBeHidden();

    // Retention Learner Tab
    await page.locator('#tabLearnerBtn').click();
    await expect(learnerTab).toBeVisible();
    await expect(syndicationTab).toBeHidden();

    // Return to Studio Core
    await page.locator('#tabStudioBtn').click();
    await expect(studioTab).toBeVisible();
  });

  test('TC-04: Directory Browser, Quick Chips, Sort Filters, and View Modes', async ({ page }) => {
    // Quick chips
    const dirInput = page.locator('#directoryInput');
    await page.getByRole('button', { name: 'Sample Shorts' }).click();
    await expect(dirInput).toHaveValue(/Sample Shorts/);

    await page.getByRole('button', { name: 'Default', exact: true }).click();
    await expect(dirInput).toHaveValue('data/input_videos');

    // Scan folder button
    const scanBtn = page.locator('#scanDirBtn');
    await scanBtn.click();

    // Verify toast appears
    const toast = page.locator('.toast-item');
    await expect(toast.first()).toBeVisible();

    // Sort buttons: Name, Duration, Size, Date
    await page.getByRole('button', { name: 'Duration' }).click();
    await page.getByRole('button', { name: 'Size' }).click();
    await page.getByRole('button', { name: 'Date' }).click();
    await page.getByRole('button', { name: 'Name' }).click();

    // View mode switch: List vs Grid
    const listBtn = page.locator('#viewListBtn');
    const gridBtn = page.locator('#viewGridBtn');
    await listBtn.click();
    await expect(page.locator('.video-table')).toBeVisible();
    await gridBtn.click();
    await expect(page.locator('.video-card').first()).toBeVisible();
  });

  test('TC-05: Framing Engine Selectors & Dynamic Interactive Wireframe Schematic', async ({ page }) => {
    const schematicTitle = page.locator('#schematicTitle');
    const schematicDesc = page.locator('#framingDescText');

    // 1. Click Dynamic 9:16 Pan
    await page.locator('#modeChipPan').click();
    await expect(schematicTitle).toContainText('Smart Portrait Pan');
    await expect(schematicDesc).toContainText('2D OSQP virtual camera trajectory');

    // 2. Click Square 1:1
    await page.locator('#modeChipSquare').click();
    await expect(schematicTitle).toContainText('Square Reaction');
    await expect(schematicDesc).toContainText('1:1 Square Reaction crop');

    // 3. Return to 3-Zone Cinema
    await page.locator('#modeChip3Zone').click();
    await expect(schematicTitle).toContainText('3-Zone Cinema-Vertical Engine');
    await expect(schematicDesc).toContainText('Zone 1: Dual-tone hook headline');
  });

  test('TC-06: Batch Extraction Count Chips & Hero CTA Label Synchronization', async ({ page }) => {
    const batchBtn = page.locator('#btnBatchNum');

    await page.getByRole('button', { name: '1', exact: true }).click();
    await expect(batchBtn).toHaveText('1');

    await page.getByRole('button', { name: '8', exact: true }).click();
    await expect(batchBtn).toHaveText('8');

    await page.getByRole('button', { name: '10', exact: true }).click();
    await expect(batchBtn).toHaveText('10');

    await page.getByRole('button', { name: '30', exact: true }).click();
    await expect(batchBtn).toHaveText('30');

    await page.getByRole('button', { name: '4', exact: true }).click();
    await expect(batchBtn).toHaveText('4');
  });

  test('TC-07: Shorts Gallery — Collection Filter Tabs, Search Bar, and Refresh', async ({ page }) => {
    // 1. Collection tabs on Studio Core
    await page.locator('#tabStudioBtn').click();
    const colBtns = page.locator('.collection-filter-btn');
    await expect(colBtns.first()).toBeVisible();

    // Test "By Movie"
    await colBtns.nth(2).click(); // By Movie

    // Test "All Shorts"
    await colBtns.nth(0).click(); // All Shorts

    // Test "Review Pending" routes to Syndication Review Queue
    await colBtns.nth(1).click();
    await expect(page.locator('#syndicationTab')).toBeVisible();

    // Return to Studio Core to test search and refresh
    await page.locator('#tabStudioBtn').click();
    const searchInput = page.locator('#shortsSearch');
    await searchInput.fill('Adventure');
    await searchInput.fill('');

    // Refresh gallery button
    const refreshBtn = page.getByRole('button', { name: /Refresh Gallery/i });
    await refreshBtn.click();
    const toast = page.locator('.toast-item');
    await expect(toast.first()).toBeVisible();
  });

  test('TC-08: Sourcing Spoke — Trends Refresh, YouTube URL Download Bar', async ({ page }) => {
    await page.locator('#tabSourcingBtn').click();

    // Refresh trends button
    const refreshTrendsBtn = page.getByRole('button', { name: /Refresh Trends/i });
    await expect(refreshTrendsBtn).toBeVisible();
    await refreshTrendsBtn.click();

    // Direct YouTube URL download input
    const ytInput = page.locator('#directYtUrl');
    await expect(ytInput).toBeVisible();
    await ytInput.fill('https://www.youtube.com/watch?v=mock');

    const downloadBtn = page.getByRole('button', { name: /Download Video/i });
    await expect(downloadBtn).toBeVisible();
  });

  test('TC-09: Syndication Hub — Multi-Platform Tabs & Clipboard Copy Actions', async ({ page, context, browserName }) => {
    // Grant clipboard permissions on Chromium only (Firefox/WebKit do not support clipboard-read)
    if (browserName === 'chromium') {
      await context.grantPermissions(['clipboard-read', 'clipboard-write']);
    }

    await page.locator('#tabSyndicationBtn').click();

    // Switch platforms: TikTok, Instagram Reels, YouTube Shorts
    const tiktokTab = page.locator('#tabTtBtn');
    await tiktokTab.click();
    await expect(tiktokTab).toHaveCSS('color', 'rgb(0, 240, 255)');

    const reelsTab = page.locator('#tabIgBtn');
    await reelsTab.click();
    await expect(reelsTab).toHaveCSS('color', 'rgb(0, 240, 255)');

    const ytTab = page.locator('#tabYtBtn');
    await ytTab.click();
    await expect(ytTab).toHaveCSS('color', 'rgb(0, 240, 255)');

    // Test Copy All button and reactive toast
    const copyBtn = page.getByRole('button', { name: /Copy All/i });
    await copyBtn.click();
    const toast = page.locator('.toast-item');
    await expect(toast.first()).toBeVisible();
  });

  test('TC-10: Mission Control HUD — Pulse Engine Toggle and Log Buffer Clearing', async ({ page }) => {
    // Open HUD
    await page.locator('#cockpitToggleBtn').click();
    const hud = page.locator('#cockpitWindow');
    await expect(hud).toHaveClass(/open/);

    // Toggle pulse engine
    const pulseToggleBtn = page.getByRole('button', { name: /Pause\/Resume/i });
    await pulseToggleBtn.click();
    await expect(page.locator('.toast-item').first()).toBeVisible();

    // Log filter buttons
    await page.getByRole('button', { name: 'INFO' }).click();
    await page.getByRole('button', { name: 'WARN' }).click();
    await page.locator('.log-filter-btn[data-level="ALL"]').click();

    // Clear logs button
    const clearBtn = page.locator('#clearLogsBtn');
    await clearBtn.click();
    await expect(page.locator('#hudLogStream')).toContainText('cleared');

    // Close HUD via close button
    await page.locator('#closeCockpitBtn').click();
    await expect(hud).not.toHaveClass(/open/);
  });

  test('TC-11: Track 2 — AI Story Studio Genre Selectors, Quick Topics, and Story Generation Dispatch', async ({ page }) => {
    // 1. Navigate to AI Story Studio tab
    const storyTabBtn = page.locator('#tabStoryBtn');
    await expect(storyTabBtn).toBeVisible();
    await storyTabBtn.click();

    const storyTab = page.locator('#storyTab');
    await expect(storyTab).toBeVisible();

    // 2. Test Quick Topic Buttons
    await page.getByRole('button', { name: /Cyberpunk Heist/i }).click();
    const topicInput = page.locator('#storyTopicInput');
    await expect(topicInput).toHaveValue(/cyberpunk courier/i);

    await page.getByRole('button', { name: /Anime Sword/i }).click();
    await expect(topicInput).toHaveValue(/magical academy/i);

    // 3. Test Genre Selection Chips
    await page.getByRole('button', { name: /Studio Ghibli/i }).click();
    await page.getByRole('button', { name: /Pixar 3D/i }).click();
    await page.getByRole('button', { name: /Photoreal 35mm/i }).click();

    // 4. Test Narrative Mode Toggles
    const singleModeBtn = page.locator('#modeSingleStoryBtn');
    const anthologyBtn = page.locator('#modeAnthologyBtn');
    await anthologyBtn.click();
    await expect(anthologyBtn).toHaveCSS('color', 'rgb(0, 240, 255)');
    await singleModeBtn.click();
    await expect(singleModeBtn).toHaveCSS('color', 'rgb(0, 240, 255)');

    // 5. Test Shot Count Chips
    await page.locator('.story-shots-chip[data-shots="3"]').click();
    await expect(page.locator('#storyShotsNumLabel')).toHaveText('3');
    await page.locator('.story-shots-chip[data-shots="4"]').click();
    await expect(page.locator('#storyShotsNumLabel')).toHaveText('4');

    // 6. Test Story Generation Dispatch CTA
    const generateBtn = page.locator('#btnGenerateStory');
    await expect(generateBtn).toBeVisible();
    await generateBtn.click();

    // Verify reactive toast and storyboard progress card reveal
    const toast = page.locator('.toast-item');
    await expect(toast.first()).toBeVisible();

    const storyboardCard = page.locator('#storyboardCard');
    await expect(storyboardCard).toBeVisible();
  });

  test('TC-12: HUD Telemetry Sync, Learner Analytics, and Story Stream Endpoint', async ({ page, request }) => {
    await page.locator('#cockpitToggleBtn').click();
    await expect(page.locator('#cockpitWindow')).toHaveClass(/open/);

    // Verify fetchTelemetry() populates HUD gauges without throwing on dead DOM IDs
    await expect(page.locator('#hudVramNum')).not.toHaveText('');
    await expect(page.locator('#hudTempText')).toContainText('Temp:');
    await expect(page.locator('#hudQuotaNum')).toContainText('/');
    await expect(page.locator('#activeStageText')).not.toHaveText('');

    // Verify Retention Learner tab populates from /api/analytics schema
    await page.locator('#closeCockpitBtn').click();
    await page.locator('#tabLearnerBtn').click();
    await expect(page.locator('#analyticsContent')).toContainText('Total Processed Shorts:');
    await expect(page.locator('#analyticsContent')).toContainText('Graduated Viral Exemplars:');

    // Verify /api/shorts/stream validates query params safely (400 on missing name, 404 on unknown)
    const missingRes = await request.get('/api/shorts/stream');
    expect(missingRes.status()).toBe(400);
    const unknownRes = await request.get('/api/shorts/stream?name=nonexistent_short.mp4');
    expect(unknownRes.status()).toBe(404);
  });

});
