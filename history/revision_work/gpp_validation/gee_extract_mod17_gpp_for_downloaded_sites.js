// Google Earth Engine script:
// Extract annual MOD17A3HGF GPP at downloaded JapanFlux2024 sites.
//
// Product: MODIS/061/MOD17A3HGF
// Band: Gpp
// Earth Engine unit: raw value * 0.0001 kg C m-2 yr-1
// Converted here to: g C m-2 yr-1 = raw * 0.1
//
// After running, export the CSV and place it in:
// history/revision_work/gpp_validation/ (relative to the repository root).
// Then run validate_mod17_against_tower_gpp.py.

var stations = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([105.478566, 12.744580]), {
    site: 'KH-Kmp',
    site_name: 'Kampong Thom Lowland Dry Evergreen Forest',
    country: 'Cambodia',
    igbp: 'EBF',
    in_gms: 1,
    forest_validation_use: 'primary_gms_forest'
  }),
  ee.Feature(ee.Geometry.Point([99.716667, 18.383333]), {
    site: 'TH-Mae',
    site_name: 'Mae Moh plantation',
    country: 'Thailand',
    igbp: 'DBF',
    in_gms: 1,
    forest_validation_use: 'primary_gms_forest'
  }),
  ee.Feature(ee.Geometry.Point([99.984167, 14.009167]), {
    site: 'TH-Kms',
    site_name: 'Kamphaeng Saen Rice Paddy',
    country: 'Thailand',
    igbp: 'CRO',
    in_gms: 1,
    forest_validation_use: 'exclude_or_sensitivity_crop_site'
  }),
  ee.Feature(ee.Geometry.Point([114.039079, 4.201007]), {
    site: 'MY-LHP',
    site_name: 'Lambir Hills National Park',
    country: 'Malaysia',
    igbp: 'EBF',
    in_gms: 0,
    forest_validation_use: 'supplementary_tropical_se_asia'
  }),
  ee.Feature(ee.Geometry.Point([114.037900, -2.340796]), {
    site: 'ID-PaB',
    site_name: 'Palangkaraya Drained Burnt forest',
    country: 'Indonesia',
    igbp: 'OSH',
    in_gms: 0,
    forest_validation_use: 'supplementary_tropical_se_asia_disturbed'
  }),
  ee.Feature(ee.Geometry.Point([113.904392, -2.323917]), {
    site: 'ID-PaD',
    site_name: 'Palangkaraya Drained Forest',
    country: 'Indonesia',
    igbp: 'EBF',
    in_gms: 0,
    forest_validation_use: 'supplementary_tropical_se_asia'
  }),
  ee.Feature(ee.Geometry.Point([113.904392, -2.323917]), {
    site: 'ID-Pag',
    site_name: 'Palangkaraya Undrained Forest',
    country: 'Indonesia',
    igbp: 'EBF',
    in_gms: 0,
    forest_validation_use: 'supplementary_tropical_se_asia'
  })
]);

var years = ee.List.sequence(2003, 2017);
var mod17 = ee.ImageCollection('MODIS/061/MOD17A3HGF').select('Gpp');

function extractYear(year) {
  year = ee.Number(year);
  var img = mod17
    .filterDate(ee.Date.fromYMD(year, 1, 1), ee.Date.fromYMD(year.add(1), 1, 1))
    .first()
    .multiply(0.1)
    .rename('gpp_mod17_gC_m2_yr');

  var centre = img.reduceRegions({
    collection: stations,
    reducer: ee.Reducer.first(),
    scale: 500
  }).map(function (f) {
    return f.set({
      year: year,
      extraction: 'centre_pixel',
      gpp_mod17_gC_m2_yr: f.get('first')
    }).select([
      'site', 'site_name', 'country', 'igbp', 'in_gms', 'forest_validation_use',
      'year', 'extraction', 'gpp_mod17_gC_m2_yr'
    ]);
  });

  var buffer750 = img.reduceRegions({
    collection: stations.map(function (f) {
      return f.buffer(750).copyProperties(f);
    }),
    reducer: ee.Reducer.mean(),
    scale: 500
  }).map(function (f) {
    return f.set({
      year: year,
      extraction: 'buffer_750m_mean',
      gpp_mod17_gC_m2_yr: f.get('mean')
    }).select([
      'site', 'site_name', 'country', 'igbp', 'in_gms', 'forest_validation_use',
      'year', 'extraction', 'gpp_mod17_gC_m2_yr'
    ]);
  });

  return centre.merge(buffer750);
}

var annual = ee.FeatureCollection(years.map(extractYear)).flatten();

Export.table.toDrive({
  collection: annual,
  description: 'downloaded_japanflux_sites_MOD17A3HGF_GPP_2003_2017',
  fileFormat: 'CSV'
});

Map.centerObject(stations, 5);
Map.addLayer(stations, {}, 'Downloaded JapanFlux2024 sites');

