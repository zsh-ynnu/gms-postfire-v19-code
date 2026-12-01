// Independent uniform-grid MOD17 NPP sampling for cross-product assessment.
// This script does NOT use the 1317(1) fire-point data.
//
// Design:
// - Study region: uploaded GMS boundary (MKarea)
// - Sampling: systematic 10 km grid in the native MODIS Sinusoidal projection
// - Domain: stable forest in 2014-2017 using MCD12Q1 LC_Type1 classes 1-5
// - Product: MODIS/061/MOD17A3HGF annual NPP and Npp_QC
// - NPP units: g C m-2 yr-1 (raw Npp multiplied by 0.1)
//
// Replace the boundary asset ID below if your uploaded asset has another name.

var GMS_BOUNDARY_ASSET_ID = 'projects/YOUR_PROJECT/assets/GMS_boundary';
var SAMPLE_SPACING_M = 10000;

var studyAreaFeatures = ee.FeatureCollection(GMS_BOUNDARY_ASSET_ID);
var studyArea = studyAreaFeatures.geometry();

function scaledNpp(imageId, year) {
  var source = ee.Image(imageId);
  var npp = source
    .select('Npp')
    .multiply(0.1)
    .rename('npp_mod17_' + year + '_gC_m2_yr');
  var qc = source
    .select('Npp_QC')
    .rename('npp_qc_' + year + '_percent');
  return npp.addBands(qc);
}

function forestMask(imageId) {
  var landCover = ee.Image(imageId).select('LC_Type1');
  return landCover.gte(1).and(landCover.lte(5));
}

var annualNpp = scaledNpp('MODIS/061/MOD17A3HGF/2014_01_01', '2014')
  .addBands(scaledNpp('MODIS/061/MOD17A3HGF/2015_01_01', '2015'))
  .addBands(scaledNpp('MODIS/061/MOD17A3HGF/2016_01_01', '2016'))
  .addBands(scaledNpp('MODIS/061/MOD17A3HGF/2017_01_01', '2017'));

var stableForest = forestMask('MODIS/061/MCD12Q1/2014_01_01')
  .and(forestMask('MODIS/061/MCD12Q1/2015_01_01'))
  .and(forestMask('MODIS/061/MCD12Q1/2016_01_01'))
  .and(forestMask('MODIS/061/MCD12Q1/2017_01_01'));

var positiveNpp = annualNpp
  .select('npp_mod17_2014_gC_m2_yr').gt(0)
  .and(annualNpp.select('npp_mod17_2015_gC_m2_yr').gt(0))
  .and(annualNpp.select('npp_mod17_2016_gC_m2_yr').gt(0))
  .and(annualNpp.select('npp_mod17_2017_gC_m2_yr').gt(0));

var samplingImage = annualNpp
  .updateMask(stableForest)
  .updateMask(positiveNpp);

// Image.sample uses the first band's native MODIS Sinusoidal projection.
// Setting only scale avoids custom-CRS parsing problems while retaining a
// systematic 10 km grid in the product's native projected coordinate system.
// The region argument limits sampling to the GMS; image.clip is intentionally
// avoided because clipping a global MODIS image to a complex WGS84 polygon can
// trigger an invalid transformation of the global image edge.
var samplingProjection = annualNpp
  .select('npp_mod17_2014_gC_m2_yr')
  .projection();

var uniformSamples = samplingImage.sample({
  region: studyArea,
  projection: samplingProjection,
  scale: SAMPLE_SPACING_M,
  geometries: true,
  tileScale: 4
});

print('Independent uniform-grid sample count', uniformSamples.size());
print('Independent uniform-grid preview', uniformSamples.limit(10));

Export.table.toDrive({
  collection: uniformSamples,
  description: 'GMS_uniform10km_stableforest_MOD17A3HGF061_NPP_2014_2017',
  fileNamePrefix: 'GMS_uniform10km_stableforest_MOD17A3HGF061_NPP_2014_2017',
  fileFormat: 'CSV',
  selectors: [
    '.geo',
    'npp_mod17_2014_gC_m2_yr',
    'npp_mod17_2015_gC_m2_yr',
    'npp_mod17_2016_gC_m2_yr',
    'npp_mod17_2017_gC_m2_yr',
    'npp_qc_2014_percent',
    'npp_qc_2015_percent',
    'npp_qc_2016_percent',
    'npp_qc_2017_percent'
  ]
});
