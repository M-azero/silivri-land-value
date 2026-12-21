// Google Earth Engine Code Editor script (https://code.earthengine.google.com)
// 1) Shows a recent cloud-free Sentinel-2 RGB image of Silivri and prints its date (for the report figure).
// 2) Builds the same remote-sensing features the project uses and exports them as GeoTIFFs (optional).
// The web application does NOT call Earth Engine: the exported/downloaded layers are stored in the backend.

// ---- study area: Silivri district (FAO GAUL level 2) -------------------------------------------------
var silivri = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM2_NAME', 'Silivri'));
Map.centerObject(silivri, 11);

// ---- 1. most recent clear Sentinel-2 scene ----------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(silivri)
  .filterDate('2026-09-01', '2026-12-21')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5))
  .sort('system:time_start', false);
var latest = ee.Image(s2.first());
var date = ee.Date(latest.get('system:time_start')).format('YYYY-MM-dd');
print('Sentinel-2 image date:', date);
var mosaic = s2.filter(ee.Filter.date(ee.Date(latest.get('system:time_start')).advance(-1, 'day'),
                                       ee.Date(latest.get('system:time_start')).advance(1, 'day'))).mosaic();
Map.addLayer(mosaic.clip(silivri.geometry().buffer(1000)),
             {bands: ['B4', 'B3', 'B2'], min: 0, max: 2500, gamma: 1.2}, 'Sentinel-2 RGB');
Map.addLayer(ee.Image().paint(silivri, 0, 2), {palette: 'yellow'}, 'Silivri boundary');

// date label on the map
date.evaluate(function (d) {
  var label = ui.Label('Sentinel-2 L2A true colour (B4-B3-B2), image date: ' + d,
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
