// Google Earth Engine Code Editor script (https://code.earthengine.google.com)
// 1) Shows a recent cloud-free Sentinel-2 RGB image of Silivri and prints its date (for the report figure).
// 2) Builds the same remote-sensing features the project uses and exports them as GeoTIFFs (optional).
// The web application does NOT call Earth Engine: the exported/downloaded layers are stored in the backend.

// ---- study area: Silivri district (FAO GAUL level 2) -------------------------------------------------
var silivri = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM2_NAME', 'Silivri'));
Map.centerObject(silivri, 11);

// ---- 1. most recent clear Sentinel-2 date that covers the whole district ----------------------------
// One satellite pass can cover only part of Silivri (the edge of its swath crosses the district), so each
// date is checked for the share of the district it covers and the share hidden by cloud or shadow (SCL).
var area = silivri.geometry();
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(area)
  .filterDate('2026-06-01', '2026-12-22')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20));
var days = s2.aggregate_array('system:time_start')
  .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct();
var dayStats = ee.FeatureCollection(days.map(function (d) {
  var start = ee.Date.parse('YYYY-MM-dd', d);
  var scl = s2.filterDate(start, start.advance(1, 'day')).mosaic().select('SCL');
  var cover = scl.gte(0).unmask(0).rename('cover');                                   // 1 where the pass has data
  var cloud = scl.eq(3).or(scl.eq(8)).or(scl.eq(9)).or(scl.eq(10)).unmask(0).rename('cloud'); // shadow, cloud, cirrus
  var stats = cover.addBands(cloud)
    .reduceRegion({reducer: ee.Reducer.mean(), geometry: area, scale: 100, maxPixels: 1e9});
  return ee.Feature(null, {date: d, cover: stats.get('cover'), cloud: stats.get('cloud')});
}));
var clear = dayStats.filter(ee.Filter.gte('cover', 0.99)).filter(ee.Filter.lte('cloud', 0.01))
  .sort('date', false);
print('Clear dates that cover all of Silivri (newest first):', clear);
// newest clear full-coverage date; if there is none, the date with the best coverage
var best = ee.Feature(ee.Algorithms.If(clear.size().gt(0), clear.first(), dayStats.sort('cover', false).first()));
var date = ee.String(best.get('date'));
var day = ee.Date.parse('YYYY-MM-dd', date);
var mosaic = s2.filterDate(day, day.advance(1, 'day')).mosaic().clip(area.buffer(1000));

// brightness stretch from the image itself (2nd to 98th percentile), the same for all three bands
var pct = mosaic.select(['B4', 'B3', 'B2'])
  .reduceRegion({reducer: ee.Reducer.percentile([2, 98]), geometry: area, scale: 60, maxPixels: 1e9});
ee.Dictionary({date: date, pct: pct}).evaluate(function (r) {
  var p = r.pct;
  var vis = {bands: ['B4', 'B3', 'B2'], gamma: 1.1,
             min: Math.min(p.B4_p2, p.B3_p2, p.B2_p2), max: Math.max(p.B4_p98, p.B3_p98, p.B2_p98)};
  Map.addLayer(mosaic, vis, 'Sentinel-2 RGB ' + r.date);
  Map.addLayer(ee.Image().paint(silivri, 0, 2), {palette: 'yellow'}, 'Silivri boundary');
  print('Sentinel-2 image date:', r.date);
  // date label on the map
  var label = ui.Label('Sentinel-2 L2A true colour (B4-B3-B2), image date: ' + r.date,
                       {fontWeight: 'bold', fontSize: '14px', padding: '6px'});
  Map.add(ui.Panel([label], null, {position: 'top-center'}));
});

// ---- 2. features (same definitions as the Python pipeline) ------------------------------------------
function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7)).or(scl.eq(11));
  return img.updateMask(ok).divide(10000);
}
var summer = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(silivri).filterDate('2026-06-01', '2026-09-15')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10)).map(maskS2).median();
var ndvi = summer.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi = summer.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = summer.normalizedDifference(['B3', 'B11']).rename('mndwi');
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().rename('elevation');
var slope = ee.Terrain.slope(dem.setDefaultProjection('EPSG:4326', null, 30)).rename('slope');
var wc = ee.ImageCollection('ESA/WorldCover/v200').first();
var built = wc.eq(50).rename('built');
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V22').filterDate('2023-01-01', '2024-12-31')
  .select('average').mean().rename('viirs');          // night lights (optional extra feature)

// buffer means (100 m for indices, 250 m for land cover), as in the Python pipeline
var k100 = ee.Kernel.circle(100, 'meters');
var k250 = ee.Kernel.circle(250, 'meters');
var stack = ee.Image.cat([
  ndvi.reduceNeighborhood(ee.Reducer.mean(), k100).rename('ndvi_100m'),
  ndbi.reduceNeighborhood(ee.Reducer.mean(), k100).rename('ndbi_100m'),
  mndwi.reduceNeighborhood(ee.Reducer.mean(), k100).rename('mndwi_100m'),
  dem, slope, built.reduceNeighborhood(ee.Reducer.mean(), k250).rename('built_share_250m'), viirs
]).clip(silivri.geometry().buffer(1000));
Map.addLayer(ndvi.clip(silivri), {min: 0, max: 0.8, palette: ['white', 'green']}, 'NDVI summer 2026', false);

Export.image.toDrive({image: stack.toFloat(), description: 'silivri_rs_features_30m', region: silivri.geometry().buffer(1000),
                      scale: 30, crs: 'EPSG:32635', maxPixels: 1e9});
