Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=b485d01bfd294204 ===
Gold sentences and facts:
Sentence 0: The Ring of Fire is a direct result of plate tectonics : the movement and collisions of lithospheric plates . The eastern section of the ring is the result of the Nazca Plate and the Cocos Plate being subducted beneath the westward - moving South American Plate . The Cocos Plate is being subducted beneath the Caribbean Plate , in Central America . A portion of the Pacific Plate and the small Juan de Fuca Plate are being subducted beneath the North American Plate . Along the northern portion , the northwestward - moving Pacific plate is being subducted beneath the Aleutian Islands arc . Farther west , the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan . The southern portion is more complex , with a number of smaller tectonic plates in collision with the Pacific plate from the Mariana Islands , the Philippines , Bougainville , Tonga , and New Zealand ; this portion excludes Australia , since it lies in the center of its tectonic plate . Indonesia lies between the Ring of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt along the south and west from Sumatra , Java , Bali , Flores , and Timor . The famous and very active San Andreas Fault zone of California is a transform fault which offsets a portion of the East Pacific Rise under southwestern United States and Mexico . The motion of the fault generates numerous small earthquakes , at multiple times a day , most of which are too small to be felt . The active Queen Charlotte Fault on the west coast of the Haida Gwaii , British Columbia , has generated three large earthquakes during the 20th century : a magnitude 7 event in 1929 ; a magnitude 8.1 in 1949 ( Canada 's largest recorded earthquake ) ; and a magnitude 7.4 in 1970 .
  Fact 0.0: The Ring of Fire is a direct result of plate tectonics.
  Fact 0.1: Plate tectonics involves the movement and collisions of lithospheric plates.
  Fact 0.2: The eastern section of the Ring of Fire is the result of the Nazca Plate being subducted beneath the westward-moving South American Plate.
  Fact 0.3: The eastern section of the Ring of Fire is the result of the Cocos Plate being subducted beneath the westward-moving South American Plate.
  Fact 0.4: The Cocos Plate is being subducted beneath the Caribbean Plate in Central America.
  Fact 0.5: A portion of the Pacific Plate is being subducted beneath the North American Plate.
  Fact 0.6: The small Juan de Fuca Plate is being subducted beneath the North American Plate.
  Fact 0.7: Along the northern portion, the northwestward-moving Pacific plate is being subducted beneath the Aleutian Islands arc.
  Fact 0.8: Farther west, the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan.
  Fact 0.9: The southern portion of the Ring of Fire is more complex.
  Fact 0.10: In the southern portion, a number of smaller tectonic plates are in collision with the Pacific plate from the Mariana Islands, the Philippines, Bougainville, Tonga, and New Zealand.
  Fact 0.11: The southern portion of the Ring of Fire excludes Australia.
  Fact 0.12: Australia is excluded from the southern portion since it lies in the center of its tectonic plate.
  Fact 0.13: Indonesia lies between the Ring of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt.
  Fact 0.14: The Alpide belt runs along the south and west of Indonesia from Sumatra, Java, Bali, Flores, and Timor.
  Fact 0.15: The San Andreas Fault zone of California is famous and very active.
  Fact 0.16: The San Andreas Fault zone of California is a transform fault.
  Fact 0.17: The San Andreas Fault offsets a portion of the East Pacific Rise under southwestern United States and Mexico.
  Fact 0.18: The motion of the San Andreas Fault generates numerous small earthquakes, at multiple times a day.
  Fact 0.19: Most of the small earthquakes generated by the San Andreas Fault are too small to be felt.
  Fact 0.20: The Queen Charlotte Fault is active.
  Fact 0.21: The Queen Charlotte Fault is on the west coast of the Haida Gwaii, British Columbia.
  Fact 0.22: The Queen Charlotte Fault has generated three large earthquakes during the 20th century.
  Fact 0.23: One of the large Queen Charlotte Fault earthquakes was a magnitude 7 event in 1929.
  Fact 0.24: One of the large Queen Charlotte Fault earthquakes was a magnitude 8.1 event in 1949, which is Canada's largest recorded earthquake.
  Fact 0.25: One of the large Queen Charlotte Fault earthquakes was a magnitude 7.4 event in 1970.

Retrieved items:
<item 1>
Ring of Fire
Currently dormant , the field is likely to erupt again with the next `` hundreds to thousands of years '' , a very short timeframe in geologic terms . The field
contains at least 40 volcanoes , most recently active about 600 years ago at Rangitoto Island , erupting 2.3 km of lava . Antarctica ( edit ) Main article :
List of volcanoes in Antarctica Mount Erebus , 1972 The Pacific Ring of Fire is completed in the south by the continent of Antarctica , which includes many
large volcanoes . The makeup and structure of the volcanoes in Antarctica change largely from the other places around the ring . In contrast , the Antarctic
Plate is almost completely surrounded by extensional zones , with several mid-ocean ridges which encircle it , with only a small subduction zone at the tip of
the Antarctic Peninsula , reaching eastward to the remote South Sandwich Islands . The most well known volcano in Antarctica is Mount Erebus , which is also the
world 's southernmost active volcano . In many respects the geology of the Antarctic Peninsula is an extension of the Andes , hence the name sometimes used by
geologists : `` Antarctandes '' .
</item 1>

<item 2>
Ring of Fire
Cascade Volcanoes Merapi Momotombo Novarupta Parícutin Pico de Orizaba Pinatubo Popocatépetl Shasta Rainier Ruapehu Nevado del Ruiz Saint Helens Tambora
Taranaki Tungurahua Usu Hoodoo Edziza Tseax The Volcano Meager Garibaldi Cayley Silverthrone Volcano Mountain Other Notable Geographic Features of the Pacific
Ring of Fire Alaska Aleutian Islands American cordillera Andes Antarctica Bali Borneo Bougainville British Columbia California Cascade Range Challenger Deep
Coast Mountains Fais Island Flores Guam Honshū Insular Mountains Java Kamchatka Kurile Islands Luzon Mariana Islands Melanesia Micronesia Mindanao New Guinea
North Island ( NZL ) Northern Mariana Islands Oregon Pacific Coast Range Pacific Ocean Polynesia Rocky Mountains San Andreas Fault Queen Charlotte Fault Sierra
Madre ( PHL ) Sierra Madre ( USA ) Sierra Madre del Sur Sierra Madre Occidental Sierra Madre Oriental South Island ( NZL ) Sulawesi Timor Washington Yap Yukon
Territory Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
Ring of Fire
It is thought to have formed as a result of back - arc extension behind the Cascadia subduction zone . Volcanoes in this belt include Mount Noel , the Clisbako
Caldera Complex , Lightning Peak , Black Dome Mountain , and many lava flows . The Anahim Volcanic Belt is a line of volcanoes stretching from just north of
Vancouver Island to near Quesnel , British Columbia . These volcanoes were formed 8 to 1 million years ago , and the Nazko Cone last erupted only 7,200 years
ago . The volcanoes generally get younger moving from the coast to the interior . These volcanoes are thought to have formed as a result of the North American
Plate sliding westward over a small hotspot , called the Anahim hotspot . The hotspot is considered similar to the one feeding the Hawaiian Islands . The belt
is defined by three large shield volcanoes ( Rainbow , Ilgachuz and the Itcha Ranges ) and 37 Quaternary basalt centers .
</item 3>

<item 4>
Ring of Fire
The eruption was preceded by a two - month series of earthquakes and steam - venting episodes caused by an injection of magma at shallow depth below the
mountain that created a huge bulge and a fracture system on Mount St. Helens ' north slope . An earthquake at 8 : 32 am on May 18 , 1980 , caused the entire
weakened north face to slide away , suddenly exposing the partly molten , gas - and steam - rich rock in the volcano to lower pressure . The rock responded by
exploding into a very hot mix of pulverized lava and older rock that sped toward Spirit Lake so fast that it quickly passed the avalanching north face . Alaska
is known for its seismic and volcanic activity , holding the record for the second - largest earthquake in the world , the Good Friday earthquake , and having
more than 50 volcanoes which have erupted since about 1760 . Volcanoes can be found not only in the mainland , but also in the Aleutian Islands . The most
recent activity in the American portion of the Ring of Fire occurred in early 2009 when Mount Redoubt in Alaska became active and finally erupted late in the
evening of March 22 .
</item 4>

<item 5>
Ring of Fire
Plateau Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen
Glacier Bay of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands
Andaman Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
Sunda Islands Lesser Sunda Islands Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula
Gazelle Peninsula Philippine Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of
Fire Regions of Europe North Nordic Northwestern Scandinavia Scandinavian Peninsula Fennoscandia Baltoscandia Sápmi West Nordic Baltic Baltic Sea Gulf of
Bothnia Gulf of Finland Iceland Faroe Islands East Danubian countries Prussia Galicia Volhynia Donbass Sloboda Ukraine Sambia Peninsula Amber Coast Curonian
Spit Izyum
</item 5>

<item 6>
Ring of Fire
Islands Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands
Marquesas Islands Society Islands Tuamotu Kermadec Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin
Atlantic Forest Caatinga Cerrado North Caribbean South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula
Paraguaná Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes
Wet Andes Dry Andes Pariacaca mountain range Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic
Peninsula East Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic
Archipelago Finnmark Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and
seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East
</item 6>

<item 7>
Ring of Fire
Sea Scotia Sea Somov Sea Weddell Sea Landlocked seas Aral Sea Caspian Sea Dead Sea Salton Sea Book Related subjects and articles Countries of the Pacific Ring
of Fire Belize Bolivia Brazil Canada Colombia Chile Costa Rica Ecuador East Timor El Salvador Micronesia Fiji Guatemala Honduras Indonesia Japan Kiribati Mexico
New Zealand Nicaragua Palau Papua New Guinea Panama Peru Philippines Russia Samoa Solomon Islands Tonga Tuvalu United States Oceanic Trenches of the Pacific
Ring of Fire Aleutian Trench Bougainville Trench Kermadec Trench Izu Bonin Trench Japan Trench Kurile Trench Mariana Trench Middle America Trench Peru -- Chile
Trench Philippine Trench Ryukyu Trench Tonga Trench Yap Trench Tectonic Plates of the Pacific Ring of Fire Antarctic Plate Australian Plate Caribbean Plate
Cocos Plate Eurasian Plate Explorer Plate Gorda Plate Juan de Fuca Plate Nazca Plate North American Plate Pacific Plate Philippine Sea Plate Rivera Plate South
American Plate Volcanoes of the Pacific Ring of Fire Baker Bulusan Cold Bay Concepción Fuego Fuji Galeras Hood Mount Erebus Krakatoa Mayon Cascade Volcanoes
Merapi Momotombo Novarupta Parícutin Pico de
</item 7>

<item 8>
Ring of Fire
Land areas ( edit ) Papua New Guinea and tectonic plates : Pacific Plate , Australian Plate , Caroline Plate , Banda Sea Plate ( as `` Mer de Banda '' ) ,
Woodlark Plate , Bird 's Head Plate , Maoke Plate , Solomon Sea Plate , North Bismarck Plate , South Bismarck Plate and Manus Plate ( in French ) Puysegur
Trench and Macquarie Ridge Taupo Volcanic Zone Kermadec Islands Tonga Islands Fiji Islands Bougainville and Solomon Islands New Hebrides Arc Bismarck Volcanic
Arc , junction Tanimbar and Kai Islands Lesser Sunda Islands Sunda Arc Andaman and Nicobar Islands Izu - Bonin - Mariana Arc Mariana Islands Bonin Islands Izu
Islands Philippine Mobile Belt Taiwan Ryukyu Islands Japan , Boso Triple Junction Kuril Islands Kamchatka Peninsula American Cordillera North American
Cordillera Aleutian Arc Aleutian Islands Aleutian Range Eastern Alaska , U.S. Northern Cordilleran Volcanic Province Cascade Volcanic Arc and Rio Grande rift
Sierra Nevada ( U.S. )
</item 8>

<item 9>
Ring of Fire
Mosquito Coast Caribbean West Indies Antilles Greater Antilles Lesser Antilles Leeward Leeward Antilles Windward Lucayan Archipelago Southern Caribbean
Aridoamerica Mesoamerica Oasisamerica Northern Middle Anglo Latin French Hispanic American Cordillera Ring of Fire LAC Regions of Oceania Australasia Gulf of
Carpentaria New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula New Zealand South Island North Island
Coromandel Peninsula Zealandia New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf Australia Capital Country Eastern Australia Lake Eyre basin
Murray -- Darling basin Northern Australia Nullarbor Plain Outback Southern Australia Maralinga Sunraysia Great Victoria Desert Gulf of Carpentaria Gulf St
Vincent Lefevre Peninsula Fleurieu Peninsula Yorke Peninsula Eyre Peninsula Mornington Peninsula Bellarine Peninsula Mount Henry Peninsula Melanesia Islands
Region Bismarck Archipelago Solomon Islands Archipelago Fiji New Caledonia Papua New Guinea Vanuatu Micronesia Caroline Islands Federated States of Micronesia
Palau Guam Kiribati Marshall Islands Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French
</item 9>

<item 10>
Ring of Fire
They are formed due to subduction zones of three main active tectonic plates namely the Eurasian Plate , Pacific Plate , and Indo - Australian Plate . Some of
the volcanoes are notable for their eruptions , for instance , Krakatau for its global effects in 1883 , Lake Toba for its supervolcanic eruption estimated to
have occurred 74,000 BP , which was responsible for six years of volcanic winter , and Mount Tambora , for the most violent eruption in recorded history in 1815
. The eruption of Mount Tambora caused widespread harvest failures in Northern Europe , the Northeastern United States , and eastern Canada in 1816 , which was
known as the Year Without a Summer . The most active volcanoes are Kelud and Mount Merapi on Java island , which have been responsible for thousands of deaths
in the region . Since AD 1000 , Kelud has erupted more than 30 times , of which the largest eruption was at scale 5 on the Volcanic Explosivity Index , while
Merapi has erupted more than 80 times .
</item 10>

<item 11>
Ring of Fire
The southern portion is more complex , with a number of smaller tectonic plates in collision with the Pacific plate from the Mariana Islands , the Philippines ,
Bougainville , Tonga , and New Zealand ; this portion excludes Australia , since it lies in the center of its tectonic plate . Indonesia lies between the Ring
of Fire along the northeastern islands adjacent to and including New Guinea and the Alpide belt along the south and west from Sumatra , Java , Bali , Flores ,
and Timor . The famous and very active San Andreas Fault zone of California is a transform fault which offsets a portion of the East Pacific Rise under
southwestern United States and Mexico . The motion of the fault generates numerous small earthquakes , at multiple times a day , most of which are too small to
be felt . The active Queen Charlotte Fault on the west coast of the Haida Gwaii , British Columbia , has generated three large earthquakes during the 20th
century : a magnitude 7 event in 1929 ; a magnitude 8.1 in 1949 ( Canada 's largest recorded earthquake ) ; and a magnitude 7.4 in 1970 .
</item 11>

<item 12>
Ring of Fire
Trans - Mexican Volcanic Belt Central America Volcanic Arc Andes North Volcanic Zone Central Volcanic Zone South Volcanic Zone Austral Volcanic Zone Scotia Arc
South Sandwich Islands Antarctica Antarctic Peninsula Victoria Land See also ( edit ) Earthquakes portal Volcanoes portal 2004 Indian Ocean earthquake and
tsunami 2010 Chile earthquake 2011 Tōhoku earthquake and tsunami Andesite line Geology of the Pacific Northwest Katsuhiko Ishibashi Pacific Rim References (
edit ) Jump up ^ `` Ring of Fire -- Pacific Ring of Fire '' . Geography.about.com. 2010 - 06 - 14 . Retrieved 2010 - 11 - 01 . Jump up ^ `` Ring of Fire '' .
USGS. 2012 - 07 - 24 . Retrieved 2013 - 06 - 13 . Jump up ^ `` Where do earthquakes occur ? '' . USGS. 2013 - 05 - 13 . Archived from the original on 2014 - 08
- 05 . Retrieved 2013 - 06 - 13 .
</item 12>

<item 13>
Ring of Fire
Ring of Fire - wikipedia Ring of Fire Jump to : navigation , search For other uses , see Ring of Fire ( disambiguation ) . The Pacific Ring of Fire Tectonic
plates of the world Great ( magnitude 8.0 + ) earthquakes 1900 -- 2017 , with the majority positioned along the Ring of Fire The Ring of Fire is a major area in
the basin of the Pacific Ocean where a large number of earthquakes and volcanic eruptions occur . In a 40,000 km ( 25,000 mi ) horseshoe shape , it is
associated with a nearly continuous series of oceanic trenches , volcanic arcs , and volcanic belts and plate movements . It has 452 volcanoes ( more than 75 %
of the world 's active and dormant volcanoes ) . The Ring of Fire is sometimes called the circum - Pacific belt . About 90 % of the world 's earthquakes and 81
% of the world 's largest earthquakes occur along the Ring of Fire .
</item 13>

<item 14>
Sub-Saharan Africa
Peninsula Bellarine Peninsula Mount Henry Peninsula Melanesia Islands Region Bismarck Archipelago Solomon Islands Archipelago Fiji New Caledonia Papua New
Guinea Vanuatu Micronesia Caroline Islands Federated States of Micronesia Palau Guam Kiribati Marshall Islands Nauru Northern Mariana Islands Wake Island
Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands Marquesas Islands Society Islands Tuamotu Kermadec
Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin Atlantic Forest Caatinga Cerrado North Caribbean
South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula Paraguaná Peninsula Orinoco Delta South Tierra del
Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes Wet Andes Dry Andes Pariacaca mountain range
Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic Peninsula East Antarctica West Antarctica Eklund
Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic
</item 14>

<item 15>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 15>

<item 16>
Ring of Fire
Map of the Ring of Fire Ring of Fire , tectonic activity The Ring of Fire at work Physical World Map 2004 - 04 - 01 CIA World Factbook ; Robinson Projection ;
standard parallels 38 ° N and 38 ° S Regions of the world Regions of Africa Central Africa Guinea region Gulf of Guinea Cape Lopez Mayombe Igboland Mbaise
Maputaland Pool Malebo Congo Basin Chad Basin Congolese rainforests Ouaddaï highlands Ennedi Plateau East Africa African Great Lakes Albertine Rift East African
Rift Great Rift Valley Gregory Rift Rift Valley lakes Swahili coast Virunga Mountains Zanj Horn of Africa Afar Triangle Al - Habash Barbara Danakil Alps Danakil
Desert Ethiopian Highlands Gulf of Aden Gulf of Tadjoura Indian Ocean islands Comoros Islands North Africa Maghreb Barbary Coast Bashmur Ancient Libya Atlas
Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba Mountains Nubia The Sudans Upper Egypt
Western Sahara West Africa Pepper Coast Gold Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin Guinean Forests of
West
</item 16>

<item 17>
Ring of Fire
Retrieved 2006 - 10 - 23 . Jump up ^ New Zealand Department of Conservation . `` Central North Island Volcanoes '' . Retrieved 2006 - 10 - 23 . Jump up ^ ``
Contingency Plan for the Auckland Volcanic Field '' ( PDF ) . Auckland Regional Council . Archived from the original ( PDF ) on 2006 - 01 - 16 . ^ Jump up to :
Skiing the Pacific Ring of Fire and Beyong : Antarctica . Retrieved 2007 - 07 - 31 . Jump up ^ `` Mount Erebus Volcano Observatory '' . New Mexico Tech .
Retrieved 2008 - 12 - 29 . External links ( edit ) Wikimedia Commons has media related to Maps of the Pacific Ring of Fire . Historic Earthquakes & Earthquake
Statistics at the United States Geological Survey DESCRIPTION : `` Ring of Fire '' , Plate Tectonics , Sea - Floor Spreading , Subduction Zones , `` Hot Spots
'' at the USGS Cascades Volcano Observatory , Vancouver , Washington Web site . Map of the Ring of Fire Ring of Fire ,
</item 17>

<item 18>
Ring of Fire
Archived from the original on 2006 - 02 - 19 . Retrieved 2007 - 07 - 31 . ^ Jump up to : Skiing the Pacific Ring of Fire and Beyond : Kamchatka & Kuril Islands
Retrieved on 2007 - 08 - 01 Jump up ^ `` LIST : Japan quake seventh largest in history '' . Smh.com.au. 2011 - 03 - 11 . Retrieved 2011 - 03 - 19 . Jump up ^ RI
sits on Pacific `` ring of fire '' : official Jump up ^ `` GeoNet Hazards Monitoring Network '' . Jump up ^ `` Science Annual Report '' . GNS. 2012 . Jump up ^
`` New Zealand Volcanoes and Volcanics '' . USGS CVO . Archived from the original on 2005 - 12 - 23 . Retrieved 2007 - 10 - 15 . Jump up ^ `` GeoNet '' . New
Zealand . ^ Jump up to : New Zealand Department of Conservation . `` Crater Lake Climb '' . Retrieved 2006 - 10 - 23 .
</item 18>

<item 19>
Ring of Fire
Washington Yap Yukon Territory Retrieved from `` https://en.wikipedia.org/w/index.php?title=Ring_of_Fire&oldid=821992961 '' Categories : Plate tectonics
Volcanology Geographic areas of seismological interest Geography of Oceania Volcanoes of the Pacific Ocean Extreme points of Earth Hidden categories : CS1 maint
: BOT : original - url status unknown Articles using GVP links in vnum format All articles with dead external links Articles with dead external links from
January 2018 Articles with permanently dead external links All articles with unsourced statements Articles with unsourced statements from August 2013 Talk
Contents About Wikipedia Afrikaans Basa Banyumasan Беларуская Български Bosanski Català Čeština Dansk Deutsch Eesti Ελληνικά Español Esperanto Euskara فارسی
Français Gaeilge Galego 한국어 हिन्दी Hrvatski Ilokano Bahasa Indonesia Íslenska Italiano עברית Basa Jawa Қазақша Latina Lietuvių
</item 19>

<item 20>
Ring of Fire
The next most seismically active region ( 5 -- 6 % of earthquakes and 17 % of the world 's largest earthquakes ) is the Alpide belt , which extends from Java to
the northern Atlantic Ocean via the Himalayas and southern Europe . All but three of the world 's 25 largest volcanic eruptions of the last 11,700 years
occurred at volcanoes in the Ring of Fire . The Ring of Fire is a direct result of plate tectonics : the movement and collisions of lithospheric plates . The
eastern section of the ring is the result of the Nazca Plate and the Cocos Plate being subducted beneath the westward - moving South American Plate . The Cocos
Plate is being subducted beneath the Caribbean Plate , in Central America . A portion of the Pacific Plate and the small Juan de Fuca Plate are being subducted
beneath the North American Plate . Along the northern portion , the northwestward - moving Pacific plate is being subducted beneath the Aleutian Islands arc .
Farther west , the Pacific plate is being subducted along the Kamchatka Peninsula arcs on south past Japan .
</item 20>
=== END ITEM id=b485d01bfd294204 ===

=== ITEM id=24ce9a2a34a1bc51 ===
Gold sentences and facts:
Sentence 0: When leaving work in Idaho 's Snake River Valley , Billy Colman sees a pack of dogs attacking a stray coonhound . He takes the stray home to feed it . Once it has rested , Billy sets it free , knowing that it will return home .
  Fact 0.0: Billy Colman leaves work in Idaho's Snake River Valley.
  Fact 0.1: Billy Colman sees a pack of dogs attacking a stray coonhound.
  Fact 0.2: Billy Colman takes the stray coonhound home to feed it.
  Fact 0.3: After the coonhound has rested, Billy Colman sets it free.
  Fact 0.4: Billy Colman knows that the coonhound will return home.

Retrieved items:
<item 1>
Where the Red Fern Grows
Reception ( edit ) Although sales of the novel began slowly , by 1974 over 90,000 copies had been sold . In 2001 , Publishers Weekly estimated that it had sold
6,754,308 copies . Today Where the Red Fern Grows is required reading in many American schools . One critic said it will please adults as well as children . I
remember crying so much through this book , and even today I tear up thinking of Old Dan and Little Ann . I also loaned this to my ( then ) children 's
librarian , because the library copy was always out . I even marked the pages , `` Get out tissue here . '' -- DeAnn Okamura I love , love , love this book with
all my heart and soul . My fourth grade teacher read it to me eons ago , and I 've read it to two of my three boys . There 's something about weeping together
uncontrollably that builds a community of readers ... -- Tess Alfonsin There is a statue of Billy and his dogs at the Idaho Falls Public Library . Every year in
Tahlequah Oklahoma there is a Red Fern festival .
</item 1>

<item 2>
Where the Red Fern Grows
Once it has rested , Billy sets it free , knowing that it will return home . The experience reminds Billy of his childhood in the Ozark Mountains of Oklahoma .
He wants a dog , and his parents offer to get him a mongrel from a neighbor . He wants two coonhounds , but his parents tell him they can not afford them .
Billy finds a magazine ad for a Kentucky kennel which breeds Redbone Coonhounds and sells them for $25 each . He goes to work performing odd jobs and saves the
$50 he needs with the help of his grandfather . Since it takes two years to do so , his grandfather writes to see if the kennel will honor the ad . They do ,
and the price has dropped so the two puppies only cost $40 . Billy 's dogs are delivered to the freight depot in Tahlequah . His family does not have
transportation , so he finds his own way to get to the depot and walks through the hills . He picks up his puppies , which are a male and a female . He buys a
gift for each member of his family with his extra $10 before heading back home .
</item 2>

<item 3>
Wilson Rawls’s 1961 children’s novel follows Billy Colman, an Oklahoma boy who saves money to buy and train two Redbone Coonhounds, Old Dan and Little Ann. The
loyal dogs help him win a championship hunt, but Old Dan dies after fighting a mountain lion, and Little Ann soon dies of grief. Billy finds a red fern growing
between their graves, a symbol of remembrance and hope. Rawls rewrote the story after burning his original manuscripts; it became a
</item 3>

<item 4>
The Last Man on Earth (TV series)
After the group says goodbye to Phil , Tandy learns that , despite Phil 's earlier claim that he had no middle name , his middle name was Stacy . Mark Boone
Junior as Patrick `` Pat '' Brown ( seasons 2 -- 4 ) , the first person Mike encounters after returning to Earth . A former tennis champion and ice cream truck
driver , he wanders the sea on a yacht , fearing that the virus has still contaminated the land and that anyone he meets could be carrying it . He also believes
the U.S. government has gone into hiding in bunkers and plotted a conspiracy to trap survivors . He abandons Mike in Miami when he thinks he has accidentally
killed him by exposing him to the virus . Between the events of `` Pitch Black '' and `` 30 Years of Science Down the Tubes '' , Pat meets two other survivors
named Darrell and Lewis while sailing around North America via the Northwest Passage . Armed with rifles , the three men approach the Malibu mansion at the
start of the third season .
</item 4>

<item 5>
Where the Red Fern Grows
As he tries to call them off , they look at him sadly and he cuts the tree down , which takes him two days and costs him blistered hands . In the end , when he
's about to give up his effort , Billy offers a short prayer for strength to continue . A strong wind starts to blow and the tree falls . Old Dan and Little Ann
take the raccoon down . Billy , Old Dan , and Little Ann go hunting almost every night and become well - known in the Ozarks . Billy and his grandfather make a
bet with Rubin and Rainie Pritchard that Old Dan and Little Ann can tree the `` ghost coon '' . It leads them on a long , complicated hunt , and Rubin and
Rainie want to give up . When they finally have it treed , Billy refuses to kill it . Rubin then orders his dog , Old Blue , to attack Old Dan , who is smaller
; and Rubin starts to beat Billy . Little Ann helps Old Dan , and together they injure Old Blue ; Rubin runs to attack them with an axe , but he trips , falls
on it and kills himself .
</item 5>

<item 6>
The material covers three novels and their reception/adaptations. Wilson Rawls’s *Where the Red Fern Grows* follows Billy and his hounds Old Dan and Little Ann,
whose deaths and graveside red fern symbolize loss and hope; the story inspired screen, stage and operatic works. Yann Martel’s *Life of Pi* follows Pi’s
227-day Pacific ordeal with tiger Richard Parker and its ambiguous competing survival stories. Mark Haddon’s award-winning *The Curious Incident
</item 6>

<item 7>
The Last Man on Earth (TV series)
His grave indicates that he was born in 1978 and died in 2023 . Jon Hamm as Darrell ( season 3 ) , a man who sails to Malibu with Pat and Lewis but is shot and
killed by Melissa in the ensuing confusion on their intentions . Laura Dern as Catherine ( season 3 ) , Pamela 's socialite friend , who purchases a bunker to
hide from the virus , but ultimately succumbs to it before she can enter . Timothy V. Murphy as Benjamin Brinton ( season 3 ) , Pamela 's husband , who dies
from the virus . Jack Black as Rear Admiral Roy Billups ( season 4 ) , a United States Navy officer and Pamela 's lover whom Pat shoots before she finally kills
Pat outright . Background and production ( edit ) The show originated from the writing team of Phil Lord and Christopher Miller , who had the idea initially for
a feature film . They approached longtime collaborator and former Saturday Night Live cast member Will Forte with the premise , who `` took a spark to it and
took it in his own direction '' , according to Miller . He was partially inspired by the series Life After People .
</item 7>

<item 8>
Where the Red Fern Grows
Eventually , they kill the mountain lion , but Old Dan is badly wounded , and Billy finds his intestines in a bush . He dies late that night . Billy is
heartbroken , and Little Ann loses the will to live , stops eating , and dies of grief a few days later on Old Dan 's grave . Billy 's father tries to tell him
that it is all for the best , because with the money they received from winning the championship hunt , they can move to town . He goes to visit Old Dan and
Little Ann 's graves and finds a giant red fern between them . According to Native American legend , only an angel can plant one . He feels ready to move on
knowing that his dogs are always going to be remembered . Films ( edit ) The novel was made into a 1974 film starring Stewart Petersen , James Whitmore ,
Beverly Garland , and Jack Ging . It was followed by a sequel in 1992 , which starred Wilford Brimley , Chad McQueen , Lisa Whelchel , and Karen Carlson . The
film was remade in 2003 and starred Joseph Ashton , Dabney Coleman , Ned Beatty and Dave Matthews .
</item 8>

<item 9>
John Boy and Billy
John Boy and Billy - wikipedia John Boy and Billy Jump to : navigation , search : For other persons named Billy James , see Billy James ( disambiguation ) . For
the character `` John Boy '' , see The Waltons . The John Boy & Billy Big Show Genre Talk , Comedy , Politics , Sports Running time 4 hours per episode , Monday
through Friday Country of origin United States Language ( s ) English Home station WRFX 99.7 Syndicates Premiere Networks Starring John Isley , Billy James ,
Robert D. Raiford , Terry Hanson , Jeff Pillars Created by John Isley , Billy James Directed by Jeff Kent Produced by Jackie Curry - Lynch Recording studio
Charlotte , North Carolina Original release November 8 , 1986 -- present Website TheBigShow.com John Isley ( born August 15 , 1956 ) and Billy James ( born
August 31 , 1957 ) , known as John Boy & Billy are American radio hosts based in Charlotte , North Carolina . Their comedic morning program The John Boy & Billy
Big Show broadcasts from 6 : 00 a.m. to 10 : 00 a.m.
</item 9>

<item 10>
Where the Red Fern Grows
I stayed in town all day . I knew she had time to read it . I called her on the phone . I just knew she was going to laugh at that writing ... but when I called
on the phone , she said , ' You get back out here to the house , I want to talk to you ... this is the most wonderful dog and boy story I 've ever heard in my
life . ' '' She encouraged him to lengthen the story , because she felt it was too short to be a novel but too long to be a short story . He went to work on
lengthening the manuscript . He wrote it longhand with no punctuation . She then typed it up and submitted it to the Saturday Evening Post . The Saturday
Evening Post rejected the manuscript in three weeks . Sophie then sent the manuscript to the Ladies ' Home Journal . She believed that a woman editor at the
Ladies ' Home Journal would like the story . About four months later , Rawls received a letter from the Ladies ' Home Journal saying that it was the wrong kind
of story for their magazine , but they wanted to send it to the Saturday Evening Post .
</item 10>

<item 11>
Where the Red Fern Grows
Billy 's grandfather enters him into a championship coon hunt , putting him against experienced hunters and the finest dogs in the country . Before it starts ,
he enters Little Ann into a conformation contest , where she wins the silver cup . On the fourth night of the hunt , Old Dan and Little Ann tree three raccoons
, making it to the final round . The sixth night , they tree one before a blizzard hits . Billy , his father , grandfather , and the judge lose sight of the
dogs . When they finally find them , Billy 's grandfather sprains his ankle . They build a fire , and when Billy 's father chops down a tree , three raccoons
jump out . Old Dan and Little Ann take two of them down , and chase the third to another tree . In the morning , the hunters find them covered with ice circling
the tree . That raccoon wins them the championship , gold cup , and $300 of jackpot money . One night Old Dan and Little Ann tree a mountain lion , and it
attacks . Billy enters the fight with his axe , hoping to save his dogs , but they end up having to save him .
</item 11>

<item 12>
Where the Red Fern Grows
Every year in Tahlequah Oklahoma there is a Red Fern festival . It is listed below in the links . See also ( edit ) List of Where the Red Fern Grows Characters
Footnotes ( edit ) Jump up ^ Where the Red Fern Grows Discussion Guide Scholastic.com ^ Jump up to : Where the Red Fern Grows ( 1974 ) on IMDb Jump up ^ IMDb :
Where the Red Fern Grows : Part Two ^ Jump up to : Wilson Rawls , Dreams Can Come True , audio recording with commentary by Jim Trelease ^ Jump up to :
http://www.trelease-on-reading.com/rawls.html Jump up ^
https://news.google.com/newspapers?nid=336&dat=19740216&id=bMdSAAAAIBAJ&sjid=AH4DAAAAIBAJ&pg=5192,3528282&hl=en Jump up ^ `` All - Time Bestselling Children 's
Books '' . PublishersWeekly.com . Retrieved 2017 - 01 - 29 .
</item 12>

<item 13>
Where the Red Fern Grows
Background ( edit ) In a talk given to a group of schoolteachers , Wilson Rawls related how he wrote the first version of the novel ( along with five full
novels , and hundreds of short stories and novelettes ) during the years that he worked on construction in Mexico and Idaho . He rolled the manuscripts up and
saved them in a trunk at his parents ' home . When he met his fiancée , Sophie , he did not want her to know about his failed dreams of becoming a writer , so
about a week before he got married he visited his parents and burned all his manuscripts . He then returned to Idaho and married Sophie . About three months
later , he confessed to his wife that he had burned all his manuscripts and had always dreamed of being a writer . She encouraged him to rewrite one of his
stories . He quit his job and wrote the novel in just three weeks . He said , `` I had it memorized . '' He would not let her read it until it was finished . He
said , `` I finished it on a Friday . I gave it to her Saturday morning and I went to town . I stayed in town all day .
</item 13>

<item 14>
Where the Red Fern Grows
Where the Red Fern Grows - wikipedia Where the Red Fern Grows Jump to : navigation , search For the film adaptations , see Where the Red Fern Grows ( 1974 film
) and Where the Red Fern Grows ( 2003 film ) . Where the Red Fern Grows First edition hardback cover Author Wilson Rawls Country United States Language English
Genre Children 's novel Publisher Doubleday Publication date 1961 Media type Print ( Hardcover ) Pages 245 pp ISBN 0 - 440 - 22814 - X OCLC 39850615 Where the
Red Fern Grows is a 1961 children 's novel by Wilson Rawls about a boy who buys and trains two Redbone Coonhound hunting dogs . Contents ( hide ) 1 Plot summary
2 Films 3 Background 4 Reception 5 See also 6 Footnotes 7 External links Plot summary ( edit ) When leaving work in Idaho 's Snake River Valley , Billy Colman
sees a pack of dogs attacking a stray coonhound . He takes the stray home to feed it . Once it has rested , Billy sets it free , knowing that it will return
home .
</item 14>

<item 15>
A cast excerpt from *Natural Born Killers* lists Wilson Ross Malinger as Kevin Wilson; Russell Means as Warren Red Cloud, Sr., also known as the Navajo Man;
Lanny Flaherty as Earl; Evan Handler as David; Balthazar Getty as a gas station attendant; Richard Lineback as Sonny; Kirk Baltz as Roger; and Steven Wright as
“Dr.” (role name incomplete).
</item 15>

<item 16>
Where the Red Fern Grows
SparkNotes : Where the Red Fern Grows . http://www.redfernfestival.com Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Where_the_Red_Fern_Grows&oldid=818839735 '' Categories : 1961 American novels American children 's novels American
novels adapted into films Novels set in Oklahoma Children 's novels about animals Doubleday ( publisher ) books Ozarks in fiction 1961 children 's books Hidden
categories : Pages to import images to Wikidata Talk Contents About Wikipedia Čeština Кыргызча Simple English Edit links This page was last edited on 5 January
2018 , at 22 : 13 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
Where the Red Fern Grows
PublishersWeekly.com . Retrieved 2017 - 01 - 29 . Jump up ^
https://news.google.com/newspapers?nid=336&dat=19730929&id=3dBSAAAAIBAJ&sjid=G38DAAAAIBAJ&pg=6645,6875378&hl=en Jump up ^ `` The Catoosa County News - Google
News Archive Search '' . news.google.com . Retrieved 2017 - 01 - 29 . Jump up ^ `` Top 100 Children 's Novels # 34 : Where the Red Fern Grows by Wilson Rawls ''
. School Library Journal . Retrieved 2017 - 02 - 10 . Jump up ^ `` Wilson Rawls '' . Idaho Falls Public Library . Retrieved 2017 - 02 - 10 . External links (
edit ) Oracle Think Quest , Education Foundation : Where the Red Fern Grows . SparkNotes : Where the Red Fern Grows .
</item 17>

<item 18>
Where the Red Fern Grows
On the way back home , he spends the night in Robber 's Cave in the Sparrow Hawk Mountains . There he builds a fire and plays with the puppies . While trying to
sleep , he hears a noise that he realizes is the cry of a mountain lion . In the morning , he continues on . He comes to a sycamore tree and sees the names Dan
and Ann carved inside a heart in the bark and decides to name the puppies Old Dan and Little Ann . To train Old Dan and Little Ann , Billy traps a raccoon with
the help of his grandfather and uses its pelt to teach them to hunt . During their training , their personalities become apparent : Old Dan is brave and strong
, while Little Ann is very intelligent . Both are very loyal to each other and to Billy . On the first night of hunting season , Billy takes Old Dan and Little
Ann out for their first hunt . He promises them that if they tree a raccoon , he will do the rest . They tree one in a large sycamore , which Billy had
previously nicknamed `` The Big Tree '' .
</item 18>

<item 19>
Where the Red Fern Grows
Upon the second submission to the Saturday Evening Post , it was accepted . It was first published in serialization in the Saturday Evening Post in 1961 under
the title The Hounds of Youth . Doubleday then accepted the book for publication . Rawls said Doubleday then `` broke my heart . '' They changed the title to
Where the Red Fern Grows , and attempted to market it to adult readers . For about six years , it languished on shelves and failed to sell . Doubleday was going
to put it out of print , but one agent named Mr. Breinholt from Salt Lake City fought for it and asked for just a few more months to market it . He got Rawls a
speaking engagement at the University of Utah to a conference of over 5,000 reading teachers and librarians . Copies of it were made available to them . When
they took it back to their schools , the children loved it , and orders began pouring in . Jim Trelease states , `` Each year since then , it has sold more
copies than the previous year . ''
</item 19>

<item 20>
The Green Mile (novel)
He is later attacked by `` Wild Bill '' Wharton , consequently wets himself , and is teased by Delacroix for it . In retaliation , Percy deliberately sabotages
Delacroix 's execution . At the end of the story he is sent to the Briar Ridge mental institution , originally considered for a job but now as a patient , after
Coffey transferred Melinda 's disease to him which caused him to kill William Wharton . He eventually lives through a hospital fire and dies in 1965 . William
`` Wild Bill '' Wharton -- The antagonist of the story . He is on death row for various crimes . He does not like the nickname `` Wild Bill '' but prefers to be
called `` Billy the Kid '' , a name which he has tattooed on his forearm . When he first arrives he manages to convince the guards that he is in a drugged
stupor , only to attack and attempt to strangle to death Dean Stanton when they reach E Block . He continues to wreak havoc on the Mile and plays tricks such as
urinating on the guards , amongst other things . He is punished by being placed in solitary confinement , but never seems to learn his lesson .
</item 20>
=== END ITEM id=24ce9a2a34a1bc51 ===

=== ITEM id=322c0b25b2ba5d09 ===
Gold sentences and facts:
Sentence 0: Minersville School District v. Gobitis, 310 U.S. 586 (1940) , was a decision by the Supreme Court of the United States involving the religious rights of public school students under the First Amendment to the United States Constitution.
  Fact 0.0: Minersville School District v. Gobitis, 310 U.S. 586 (1940), was a decision by the Supreme Court of the United States.
  Fact 0.1: Minersville School District v. Gobitis involved the religious rights of public school students.
  Fact 0.2: Minersville School District v. Gobitis involved religious rights under the First Amendment to the United States Constitution.
Sentence 1: Gravel v. United States, 408 U.S. 606 (1972), was a case regarding the protections offered by the Speech or Debate Clause of the United States Constitution.
  Fact 1.0: Gravel v. United States, 408 U.S. 606 (1972), was a case.
  Fact 1.1: Gravel v. United States concerned the protections offered by the Speech or Debate Clause of the United States Constitution.

Retrieved items:
<item 1>
Abington School District v. Schempp
Abington School District v. Schempp, 374 U.S. 203 (1963) , was a United States Supreme Court case in which the Court decided 8–1 in favor of the respondent,
Edward Schempp, and declared school-sponsored Bible reading in public schools in the United States to be unconstitutional.

 The Chief Justice of the Supreme Court during this case was Earl Warren.
</item 1>

<item 2>
McCollum v. Board of Education
McCollum v. Board of Education, 333 U.S. 203 (1948), was a landmark 1948 United States Supreme Court case related to the power of a state to use its
tax-supported public school system to aid religious instruction.

 The case was a test of the separation of church and state with respect to education.
</item 2>

<item 3>
Seminole Tribe of Florida v. Florida
Seminole Tribe of Florida v. Florida, 517 U.S. 44 (1996) , was a United States Supreme Court case which held that Article One of the U.S. Constitution did not
give the United States Congress the power to abrogate the sovereign immunity of the states that is further protected under the Eleventh Amendment.

 Such abrogation is permitted where it is necessary to enforce the rights of citizens guaranteed under the Fourteenth Amendment as per "Fitzpatrick v. Bitzer"
427 U.S. 445 (1976).

 The case also held that the doctrine of "Ex parte Young", 209 U.S. 123 (1908), which allows state officials to be sued in their official capacity for
prospective injunctive relief, was inapplicable under these circumstances, because any remedy was limited to the one that Congress had provided.
</item 3>

<item 4>
Idaho v. Coeur d'Alene Tribe of Idaho
Idaho v. Coeur d'Alene Tribe of Idaho, 521 U.S. 261 (1997), was a United States Supreme Court case in which the Court held that the Coeur d'Alene Tribe could
not maintain an action against the state of Idaho to press its claim to Lake Coeur d'Alene due to the state's Eleventh Amendment immunity from suit,
notwithstanding the exception recognized in "Ex parte Young".

 The case was an important precedent for aboriginal title in the United States and sovereign immunity in the United States.
</item 4>

<item 5>
Minersville School District v. Gobitis
Minersville School District v. Gobitis, 310 U.S. 586 (1940) , was a decision by the Supreme Court of the United States involving the religious rights of public
school students under the First Amendment to the United States Constitution.

 The Court ruled that public schools could compel students—in this case, Jehovah's Witnesses—to salute the American Flag and recite the Pledge of Allegiance
despite the students' religious objections to these practices.

 This decision led to increased persecution of Witnesses in the United States.

 The Supreme Court overruled this decision a mere three years later, in "West Virginia State Board of Education v. Barnette", 319 U.S. 624 (1943).
</item 5>

<item 6>
Forest Grove School District v. T. A.
Forest Grove School District v. T. A., 557 U.S. 230 (2009), is a case in which the United States Supreme Court held that the Individuals with Disabilities
Education Act (IDEA) authorizes reimbursement for private special education services when a public school fails to provide a "free appropriate public education"
(FAPE) and the private school placement is appropriate, regardless of whether the child previously received special education services through the public
school.
</item 6>

<item 7>
Safford Unified School District v. Redding
Safford Unified School District v. Redding, 557 U.S. 364 (2009) , was a United States Supreme Court case in which the Court held that a strip search of a middle
schooler violated the Fourth Amendment to the United States Constitution where the school lacked reasons to suspect either that the drugs (Ibuprofen) presented
a danger or that they were concealed in her underwear.

 The court also held, however, that because this was not clearly established law prior to the court's decision, the officials involved were shielded from
liability by qualified immunity.
</item 7>

<item 8>
Toland, Pennsylvania
Toland is an unincorporated community in Cumberland County, Pennsylvania, United States.

 The very small village is located on Pine Grove Road, east of Mountain Creek Campground.

 Michaux State Forest, the site of Laurel Lake, Fuller Lake and Pine Grove Furnace State Park lie a few miles to the west near the intersection of Pine Grove
Road and PA route 233.

 Toland has a mailing address of Gardners Pennsylvania, because the size of the community doesn't warrant a post-office, nor an official incorporated name.

 What is now a sand pit operation was originally a clay bank mining operation that was the reason for the location of the village of Toland.

 Less than 50 people reside in the close-knit community, which was built for the clay bank company workers in the first quarter of the 20th century.

 The original community of Toland, Pennsylvania consisted of 11 duplex houses, built side by side along Pine Grove Road, with less than 0.17 of an acre of land
to each.

 Additional homes have been built since.

 When the community was originally built there was only a common well with a hand pump for all of the families to draw from.
</item 8>

<item 9>
Cedar Rapids Community School Dist. v. Garret F.
Cedar Rapids Community School District v. Garret F., 526 U.S. 66 (1999) , was a United States Supreme Court case in which the Court ruled that the related
services provision in the Individuals with Disabilities Education Act (IDEA) required public school districts to fund "continuous, one-on-one nursing care for
disabled children" despite arguments from the school district concerning the costs of the services."

 The judges relied heavily on Irving Independent School Dist.

 v. Tatro, 468 U. S. 883 (1984).

 Under the Court's reading of the IDEA's relevant provisions, medical treatments such as suctioning, ventilator checks, catheterization, and others which can be
administered by non-physician personnel come within the parameters of the special education law's related services.

 Disability advocates considered the Court decision to be a "substantial victory for families of children with disabilities."

 Amendments were made in the Education Flexibility Partnership Act of 1999 to increase IDEA funding as a result of the case.
</item 9>

<item 10>
Bethel School District v. Fraser
Bethel School District v. Fraser, 478 U.S. 675 (1986), was a landmark decision by the United States Supreme Court involving free speech in public schools.

 High school student Matthew Fraser was suspended from school in the Bethel School District for making a speech including sexual double entendres at a school
assembly.

 The Supreme Court held that his suspension did not violate the First Amendment.
</item 10>

<item 11>
Franklin-Creighton Mine
The Franklin-Creighton Mine was a Georgia Gold Rush gold mine located off what is now Yellow Creek Road in the town of Ball Ground in Cherokee County, Georgia.

 The mine, located along the Etowah River, was initially known as the Franklin Mine because it was started by a widow, Mrs. Mary G. Franklin, who obtained a 40
acre lot in the Gold Lottery of 1832.

 Around 1883, the mine became known as the Creighton Mine or the Franklin-Creighton Mine.

 This mine was one of the most productive and continued to operate many years after other area mines had ceased operations.

 Some estimate that it was yielding $1000 per day in 1893 and others place its total production after 1880 at as much as $1,000,000.

 The mine was shut down in 1913 as a result of a collapsed shaft which caused the mine to flood.
</item 11>

<item 12>
Gravel v. United States
Gravel v. United States, 408 U.S. 606 (1972), was a case regarding the protections offered by the Speech or Debate Clause of the United States Constitution.

 In the case, the Supreme Court of the United States held that the privileges and immunities of the Constitution's Speech or Debate Clause enjoyed by members of
Congress also extend to Congressional aides, but not to activity outside the legislative process.
</item 12>

<item 13>
Criminal law in the Waite Court
Notable cases include "United States v. Cruikshank" (1875), "United States v. Reese" (1875), "Reynolds v. United States" (1878), "Wilkerson v. Utah" (1879), the
"Trade-Mark Cases" (1879), "Strauder v. West Virginia" (1880), "Pace v. Alabama" (1883), "United States v. Harris" (1883), "Ex parte Crow Dog" (1883), "Hurtado
v. California" (1884), "Clawson v. United States" (1885), "Yick Wo v. Hopkins" (1886), "United States v. Kagama" (1886), "Ker v. Illinois" (1886), and "Mugler
v. Kansas" (1887).
</item 13>

<item 14>
Ex parte Young
Ex parte Young, 209 U.S. 123 (1908) , is a United States Supreme Court case that allows suits in federal courts against officials acting on behalf of states of
the union to proceed despite the State's Sovereign immunity, when the State acted unconstitutionally.
</item 14>

<item 15>
Chy Lung v. Freeman
Chy Lung v. Freeman, 92 U.S. 275 (1876) was a United States Supreme Court case where the Supreme Court ruled that the power to set rules surrounding
immigration, and to manage foreign relations, rested with the United States Federal Government, rather than with the states.

 The case has been cited in other Supreme Court cases related to government authority on matters relating to immigration policy and immigration enforcement,
most recently in "Arizona v. United States" (2012).
</item 15>

<item 16>
Criminal law in the Chase Court
The Chase Court (1864–1873) issued thirty-five opinions in criminal cases over nine years, at a significantly higher rate than the Marshall Court or Taney Court
before it.

 Notable such cases include "Ex parte Milligan" (1866), "Pervear v. Massachusetts" (1866), "Ex parte McCardle" (1867, 1869), "Ex parte Yerger" (1868), and
"United States v. Kirby" (1868).
</item 16>

<item 17>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 17>

<item 18>
Owasso Independent School District v. Falvo
Owasso Independent School District v. Falvo, 534 U.S. 426 (2002) , was a case in which the United States Supreme Court held in favor of the school district that
students scoring each other's tests and calling out the grades do not violate the Family Educational Rights and Privacy Act of 1974 (FERPA).

 Justice Kennedy wrote the opinion for the unanimous court.

 Justice Scalia wrote a concurring opinion in which he agreed with the ruling, but took issue with parts of Kennedy's opinion.
</item 18>

<item 19>
Elk Grove Unified School District v. Newdow
Elk Grove Unified School District v. Newdow, 542 U.S. 1 (2004), was a case decided by the U.S. Supreme Court.

 The lawsuit, originally filed as Newdow v. United States Congress, Elk Grove Unified School District, et al. in 2000, led to a 2002 ruling by the United States
Court of Appeals for the Ninth Circuit that the words "under God" in the Pledge of Allegiance are an endorsement of religion and therefore violate the
Establishment Clause of the First Amendment to the United States Constitution.

 After an initial decision striking the congressionally added "one nation under God" language, [Newdow v. U.S. Congress, 292 F.3d 597 (9th Cir.

 2002), the superseding opinion on denial of rehearing en banc was more limited, holding that compelled recitation of the language by school teachers to
students was invalid.

 [328 F.3d 466 (9th Cir.

 2003).
</item 19>

<item 20>
Leviathan Mine
Leviathan Mine is a United States superfund site (CERCLIS ID: CAD98067685) at an abandoned open-pit sulfur mine located in Alpine County, California.

 The mine is located at on the eastern slope of the Sierra Nevada at about 7,000 ft elevation, 6 mi east of Markleeville and 24 mi southeast of Lake Tahoe.

 The mine site comprises approximately 250 acre of land surrounded by the Toiyabe National Forest, which is only accessible a few months a year.

 The approximately 22 million tons of sulfur ore-containing crushed rock at the mine are responsible for contaminating the Leviathan and Aspen Creek, which join
with Mountaineer Creek to form Bryant Creek which ultimately empties into the East Fork of the Carson River.

 These water bodies are listed as 303(d) impaired.

 The site location is seismically active.
</item 20>
=== END ITEM id=322c0b25b2ba5d09 ===
