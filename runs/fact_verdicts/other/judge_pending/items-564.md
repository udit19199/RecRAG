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

This file has 4 items.

=== ITEM id=dca683e84f1dbb63 ===
Gold sentences and facts:
Sentence 0: The trade winds are the prevailing pattern of easterly surface winds found in the tropics , within the lower portion of the Earth 's atmosphere , in the lower section of the troposphere near the Earth 's equator . The trade winds blow predominantly from the northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere , strengthening during the winter and when the Arctic oscillation is in its warm phase . Trade winds have been used by captains of sailing ships to cross the world 's oceans for centuries , and enabled European empire expansion into the Americas and trade routes to become established across the Atlantic and Pacific oceans .
  Fact 0.0: Trade winds are the prevailing pattern of easterly surface winds found in the tropics.
  Fact 0.1: Trade winds are found within the lower portion of the Earth's atmosphere.
  Fact 0.2: Trade winds are found in the lower section of the troposphere near the Earth's equator.
  Fact 0.3: Trade winds blow predominantly from the northeast in the Northern Hemisphere.
  Fact 0.4: Trade winds blow predominantly from the southeast in the Southern Hemisphere.
  Fact 0.5: Trade winds strengthen during the winter.
  Fact 0.6: Trade winds strengthen when the Arctic oscillation is in its warm phase.
  Fact 0.7: Trade winds have been used by captains of sailing ships to cross the world's oceans for centuries.
  Fact 0.8: Trade winds enabled European empire expansion into the Americas.
  Fact 0.9: Trade winds enabled trade routes to become established across the Atlantic and Pacific oceans.

Retrieved items:
<item 1>
Trade winds
Encyclopedia of world climatology . Springer . p. 128 . ISBN 978 - 1 - 4020 - 3264 - 6 . Retrieved 2009 - 11 - 09 . Jump up ^ Bob Rauber ( 2009 - 05 - 22 ) . ``
Research - The Rain in Cumulus over the Ocean Campaign '' . Retrieved 2009 - 11 - 08 . Jump up ^ James P. Terry ( 2007 ) . Tropical cyclones : climatology and
impacts in the South Pacific . Springer . p. 8 . ISBN 978 - 0 - 387 - 71542 - 1 . Retrieved 2009 - 11 - 08 . Jump up ^ G.E. Pieter & F. Augustinus . `` The
influence of the trade winds on the coastal development of the Guianas at various scale levels : a synthesis '' . Marine Geology. 208 ( 2 - 4 ) : 145 -- 151 .
Bibcode : 2004MGeol. 208 ... 145A .
</item 1>

<item 2>
Trade winds
Shallow cumulus clouds are seen within trade wind regimes , and are capped from becoming taller by a trade wind inversion , which is caused by descending air
aloft from within the subtropical ridge . The weaker the trade winds become , the more rainfall can be expected in the neighboring landmasses . Contents ( hide
) 1 History 2 Cause 3 Weather effects 4 See also 5 References History ( edit ) A Spanish galleon See also : Age of Discovery , Volta do Mar , and Age of sail
The term trade winds originally derives from the early fourteenth century late Middle English word ' trade , ' meaning `` path '' or `` track . '' The
Portuguese recognized the importance of the trade winds ( then the Volta do mar , meaning in Portuguese `` turn of the sea '' but also `` return from the sea ''
) in navigation in both the north and south Atlantic ocean as early as the 15th century . From West Africa , the Portuguese had to sail away from continental
Portugal , that is , to west and northwest . They could then turn northeast , to the area around the Azores islands , and finally east to mainland Europe .
</item 2>

<item 3>
Sahara
At present ( 2000 AD ) , we are in a dry period , but it is expected that the Sahara will become green again in 15000 years ( 17000 AD ) . When the North
African monsoon is at its strongest annual precipitation and subsequent vegetation in the Sahara region increase , resulting in conditions commonly referred to
as the `` green Sahara '' . For a relatively weak North African monsoon , the opposite is true , with decreased annual precipitation and less vegetation
resulting in a phase of the Sahara climate cycle known as the `` desert Sahara '' . The idea that changes in insolation ( solar heating ) caused by long - term
changes in the Earth 's orbit are a controlling factor for the long - term variations in the strength of monsoon patterns across the globe was first suggested
by Rudolf Spitaler in the late nineteenth century , The hypothesis was later formally proposed and tested by the meteorologist John Kutzbach in 1981 . Kutzbach
's ideas about the impacts of insolation on global monsoonal patterns have become widely accepted today as the underlying driver of long term monsoonal cycles .
</item 3>

<item 4>
Geography of Nigeria
The Tropical Maritime Airmass is a warm humid and unstable trade wind due to its warmth . Convectional currents are easily set up within the airmass whenever
there is little instability in the airmass as a result of a slight to a very high orographic uplift in mountainous regions like the obudu plateau or the heating
of the land which can trigger the formation of cumulonimbus cloud leading to thunderstorms within the airmass . During the dominance of the Tropical Maritime
Airmass ( MT ) in the rainy season of Nigeria , mornings are bright and sunny , the sun 's heating of the land in the mornings and afternoons sets up
convectional currents , these currents rise vertically and cumulonimbus clouds are formed , by afternoons to evenings , torrential downpour follows . The
Easterly wave or the African easterly waves is another major contributor of rainfall during the summer monsoons months of May to September in Nigeria . The
nature of this waves changes at about the 15 degrees line . The waves that pass south of this line carry moisture and create convection that leads to rain
clouds .
</item 4>

<item 5>
Geography of Nigeria
These are the dry season and the rainy season . The dry season is accompanied by a dust laden airmass from the Sahara Desert , locally known as Harmattan , or
by its main name , The Tropical Continental ( CT ) airmass , while the rainy season is heavily influenced by an airmass originating from the south atlantic
ocean , locally known as the south west wind , or by its main name , The Tropical Maritime ( MT ) airmass . These two major wind systems in Nigeria are known as
the trade winds . Trade winds ( edit ) Tropical Maritime airmass ( edit ) The tropical maritime airmass ( MT ) is responsible for Nigeria 's rainy season . This
wind ( the tropical maritime airmass ) invades the country from February in the southern part of Nigeria while it takes longer for the wind to fully cover the
whole of the country , reaching the northern part of Nigeria in June . Its invasion is as a result of the northward retreat , of the tropical continental
airmass ( CT ) known as the harmattan .
</item 5>

<item 6>
Trade winds
Trade winds - wikipedia Trade winds Jump to : navigation , search This article is about the weather phenomenon . For other uses , see Tradewind . The westerlies
( blue arrows ) and trade winds ( yellow and brown arrows ) The trade winds are the prevailing pattern of easterly surface winds found in the tropics , within
the lower portion of the Earth 's atmosphere , in the lower section of the troposphere near the Earth 's equator . The trade winds blow predominantly from the
northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere , strengthening during the winter and when the Arctic oscillation is in
its warm phase . Trade winds have been used by captains of sailing ships to cross the world 's oceans for centuries , and enabled European empire expansion into
the Americas and trade routes to become established across the Atlantic and Pacific oceans . In meteorology , the trade winds act as the steering flow for
tropical storms that form over the Atlantic , Pacific , and southern Indian Oceans and make landfall in North America , Southeast Asia , and Madagascar and
eastern Africa , respectively . Trade winds also transport African dust westward across the Atlantic Ocean into the Caribbean Sea , as well as portions of
southeastern North America .
</item 6>

<item 7>
Sahara
Kutzbach never formally named his hypothesis and as such it is referred to here as the `` Orbital Monsoon Hypothesis '' as suggested by Ruddiman in 2001 .
During the last glacial period , the Sahara was much larger than it is today , extending south beyond its current boundaries . The end of the glacial period
brought more rain to the Sahara , from about 8000 BC to 6000 BC , perhaps because of low pressure areas over the collapsing ice sheets to the north . Once the
ice sheets were gone , the northern Sahara dried out . In the southern Sahara , the drying trend was initially counteracted by the monsoon , which brought rain
further north than it does today . By around 4200 BC , however , the monsoon retreated south to approximately where it is today , leading to the gradual
desertification of the Sahara . The Sahara is now as dry as it was about 13,000 years ago . The Sahara pump theory describes this cycle . During periods of a
wet or `` Green Sahara '' , the Sahara becomes a savanna grassland and various flora and fauna become more common .
</item 7>

<item 8>
Earth rainfall climatology
The winds pick up again in June , which is why this phenomenon is also referred to as `` the return of the westerlies '' . The rain usually arrives in two waves
, at the beginning of June and again in mid to late June . The European monsoon is not a monsoon in the traditional sense in that it does n't meet all the
requirements to be classified as such . Instead the Return of the Westerlies is more regarded as a conveyor belt that delivers a series of low pressure centres
to Western Europe where they create unseasonable weather . These storms generally feature significantly lower than average temperatures , fierce rain or hail ,
thunder and strong winds . The Return of the Westerlies affects Europe 's Northern Atlantic coastline , more precisely Ireland , Great Britain , the Benelux
countries , Western Germany , Northern France and parts of Scandinavia . There are cycles seen within the rainfall data from Northern Europe between Great
Britain and Germany , which are seen at a 16 - year interval . Southern Europe experiences a 22 - year cycle in rainfall variation . Other smaller term cycles
are seen at 10 - 12 year and 6 - 7 year periods within the rainfall record .
</item 8>

<item 9>
Trade winds
`` trade winds '' . Glossary of Meteorology . American Meteorological Society . Archived from the original on 2008 - 12 - 11 . Retrieved 2008 - 09 - 08 . Jump
up ^ Ralph Stockman Tarr and Frank Morton McMurry ( 1909 ). Advanced geography . W.W. Shannon , State Printing , pp. 246 . Retrieved on 2009 - 04 - 15 . Jump up
^ JetStream ( 2008 ) . `` How to read weather maps '' . National Weather Service . Retrieved 2007 - 05 - 16 . Jump up ^ Glossary of Meteorology ( June 2000 ) .
`` Tropical air '' . American Meteorological Society . Retrieved 2009 - 10 - 28 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Trade air '' . American
Meteorological Society . Retrieved 2009 - 10 - 28 . Jump up ^ John E. Oliver ( 2005 ) . Encyclopedia of world climatology . Springer .
</item 9>

<item 10>
Trade winds
The cold phase of the AO leads to weaker trade winds . When the trade winds are weaker , more extensive areas of rain fall upon landmasses within the tropics ,
such as Central America . During mid-summer in the Northern Hemisphere ( July ) , the westward - moving trade winds south of the northward - moving subtropical
ridge expand northwestward from the Caribbean sea into southeastern North America ( Florida and Gulf Coast ) . When dust from the Sahara moving around the
southern periphery of the ridge travels over land , rainfall is suppressed and the sky changes from a blue to a white appearance which leads to an increase in
red sunsets . Its presence negatively impacts air quality by adding to the count of airborne particulates . Although the Southeast USA has some of the cleanest
air in North America , much of the African dust that reaches the United States affects Florida . Since 1970 , dust outbreaks have worsened due to periods of
drought in Africa . There is a large variability in the dust transport to the Caribbean and Florida from year to year . Dust events have been linked to a
decline in the health of coral reefs across the Caribbean and Florida , primarily since the 1970s .
</item 10>

<item 11>
Trade winds
Those that develop over land ( continental ) are drier and hotter than those that develop over oceans ( maritime ) , and travel northward on the western
periphery of the subtropical ridge . Maritime tropical air masses are sometimes referred to as trade air masses . The one region of the Earth which has an
absence of trade winds is the north Indian ocean . Weather effects ( edit ) Clouds which form above regions within trade wind regimes are typically composed of
cumulus which extend no more than 4 kilometres ( 13,000 ft ) in height , and are capped from being taller by the trade wind inversion . Trade winds originate
more from the direction of the poles ( northeast in the Northern Hemisphere , southeast in the Southern Hemisphere ) during the cold season , and are stronger
in the winter than the summer . As an example , the windy season in the Guianas , which lie at low latitudes in South America , occurs between January and April
. When the phase of the Arctic oscillation ( AO ) is warm , trade winds are stronger within the tropics . The cold phase of the AO leads to weaker trade winds .
</item 11>

<item 12>
Trade winds
Microbes And The Dust They Ride In On Pose Potential Health Risks . Retrieved on 2007 - 06 - 10 . Jump up ^ Usinfo.state.gov ( 2003 ) . Study Says African Dust
Affects Climate in U.S. , Caribbean . Archived 2007 - 06 - 20 at the Wayback Machine . Retrieved on 2007 - 06 - 10 . Jump up ^ U.S. Geological Survey ( 2006 ) .
Coral Mortality and African Dust . Retrieved on 2007 - 06 - 10 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Trade_winds&oldid=817251427 ''
Categories : Climate patterns Atmospheric dynamics Wind Age of Sail Hidden categories : Webarchive template wayback links Good articles Talk Contents About
Wikipedia Azərbaycanca Bân - lâm - gú Беларуская Български Català Čeština Dansk Deutsch Eesti Ελληνικά Español Esperanto Euskara فارسی Français Gaeilge
</item 12>

<item 13>
Economy of India
Over time , traders organised themselves into associations which received state patronage . Historians Tapan Raychaudhuri and Irfan Habib claim this state
patronage for overseas trade came to an end by the thirteenth century AD , when it was largely taken over by the local Parsi , Jewish , Syrian Christian and
Muslim communities , initially on the Malabar and subsequently on the Coromandel coast . Atashgah is a temple built by Indian traders before 1745 , west of the
Caspian Sea . The inscription shown is in Sanskrit ( above ) and Persian . Other scholars suggest trading from India to West Asia and Eastern Europe was active
between the 14th and 18th centuries . During this period , Indian traders settled in Surakhani , a suburb of greater Baku , Azerbaijan . These traders built a
Hindu temple , which suggests commerce was active and prosperous for Indians by the 17th century . Further north , the Saurashtra and Bengal coasts played an
important role in maritime trade , and the Gangetic plains and the Indus valley housed several centres of river - borne commerce .
</item 13>

<item 14>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 14>

<item 15>
Trade winds
The subsident ( sinking ) air is relatively dry because as it descends , the temperature increases , but the absolute humidity remains constant , which lowers
the relative humidity of the air mass . This warm , dry air is known as a superior air mass and normally resides above a maritime tropical ( warm and moist )
air mass . An increase of temperature with height is known as a temperature inversion . When it occurs within a trade wind regime , it is known as a trade wind
inversion . The surface air that flows from these subtropical high - pressure belts toward the Equator is deflected toward the west in both hemispheres by the
Coriolis effect . These winds blow predominantly from the northeast in the Northern Hemisphere and from the southeast in the Southern Hemisphere . Because winds
are named for the direction from which the wind is blowing , these winds are called the northeasterly trade winds in the Northern Hemisphere and the
southeasterly trade winds in the Southern Hemisphere . The trade winds of both hemispheres meet at the doldrums . As they blow across tropical regions , air
masses heat up over lower latitudes due to more direct sunlight .
</item 15>

<item 16>
Trade winds
See also ( edit ) Intertropical Convergence Zone Winds in the Age of Sail Westerly wind burst Volta do mar References ( edit ) Jump up ^ Carol G. Braham ; Enid
Pearsons ; Deborah M. Posner ; Georgia S. Maas & Richard Goodman ( 2001 ) . Random House Webster 's College Dictionary ( second ed . ) . Random House . p. 1385
. ISBN 0 - 375 - 42560 - 8 . Jump up ^ Hermann R. Muelder ( 2007 ) . Years of This Land - A Geographical History of the United States . Read Books . p. 38 .
ISBN 978 - 1 - 4067 - 7740 - 6 . Retrieved 2009 - 11 - 09 . ^ Jump up to : Derek Hayes ( 2001 ) . Historical atlas of the North Pacific Ocean : maps of
discovery and scientific exploration , 1500 - 2000 . Douglas & McIntyre . p. 18 . ISBN 978 - 1 - 55054 - 865 - 5 .
</item 16>

<item 17>
Trade winds
Between 1847 and 1849 , Matthew Fontaine Maury collected enough information to create wind and current charts for the world 's oceans . Cause ( edit ) 3D map
showing Hadley cells in relationship to trade winds on the surface . See also : Air mass , Hadley cell , Humidity , Intertropical Convergence Zone , Monsoon ,
Monsoon trough , Near - equatorial trough , and Prevailing winds As part of the Hadley cell circulation , surface air flows toward the equator while the flow
aloft is towards the poles . A low - pressure area of calm , light variable winds near the equator is known as the doldrums , near - equatorial trough ,
intertropical front , or the Intertropical Convergence Zone . When located within a monsoon region , this zone of low pressure and wind convergence is also
known as the monsoon trough . Around 30 ° in both hemispheres , air begins to descend toward the surface in subtropical high - pressure belts known as
subtropical ridges .
</item 17>

<item 18>
Trade winds
Bibcode : 2004MGeol. 208 ... 145A . doi : 10.1016 / j. margeo. 2004.04. 007 . Jump up ^ Robert R. Steward ( 2005 ) . `` The Ocean 's Influence on North American
Drought '' . Texas A&M University . Retrieved 2009 - 11 - 08 . Jump up ^ John E. Oliver ( 2005 ) . Encyclopedia of world climatology . Springer . p. 185 . ISBN
978 - 1 - 4020 - 3264 - 6 . Retrieved 2009 - 11 - 08 . Jump up ^ Science Daily ( 1999 - 07 - 14 ) . African Dust Called A Major Factor Affecting Southeast U.S.
Air Quality . Retrieved on 2007 - 06 - 10 . Jump up ^ Science Daily ( 2001 - 06 - 15 ) . Microbes And The Dust They Ride In On Pose Potential Health Risks .
</item 18>

<item 19>
Trade winds
ISBN 978 - 1 - 4437 - 2300 - 8 . Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Doldrums '' . American Meteorological Society .
Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Intertropical Convergence Zone '' . American Meteorological Society . Retrieved
2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Monsoon Trough '' . American Meteorological Society . Archived from the original on 2009 -
06 - 17 . Retrieved 2009 - 11 - 09 . Jump up ^ Glossary of Meteorology ( June 2000 ) . `` Superior air '' . American Meteorological Society . Retrieved 2009 -
10 - 28 . Jump up ^ Glossary of Meteorology ( 2009 ) . `` trade winds '' . Glossary of Meteorology .
</item 19>

<item 20>
Earth rainfall climatology
Within of Madagascar , trade winds bring moisture up the eastern slopes of the island , which is deposited as rainfall , and brings drier downsloped winds to
areas south and west leaving the western sections of the island in a rain shadow . This leads to significantly more rainfall over northeast sections of the
island than the southwestern portions of Madagascar . Southern Africa receives most of its rainfall from summer convective storms and with extratropical
cyclones moving through the Westerlies . Once a decade , tropical cyclones lead to excessive rainfall across the region . Asia ( edit ) A large annual rainfall
minimum , composed primarily of deserts , stretches from the Gobi Desert in Mongolia west - southwest through Pakistan and Iran into the Arabian Desert in Saudi
Arabia . Rainfall around the continent is favored across its southern portion from India east and northeast across the Philippines and southern China into Japan
due to the monsoon advecting moisture primarily from the Indian Ocean into the region . The monsoon trough can reach as far north as the 40th parallel in East
Asia during August before moving southward thereafter .
</item 20>
=== END ITEM id=dca683e84f1dbb63 ===

=== ITEM id=955ea61f5df9a7b8 ===
Gold sentences and facts:
Sentence 0:  The 381-ton vessel was armed with a 12-pounder 12cwt QF gun, a 20mm Oerlikon cannon, a .303-inch Vickers machine gun, and four Type D depth charges, and was commissioned into the RAN on 11 June 1941.
  Fact 0.0: The vessel weighed 381 tons.
  Fact 0.1: The vessel was armed with a 12-pounder 12cwt QF gun.
  Fact 0.2: The vessel was armed with a 20mm Oerlikon cannon.
  Fact 0.3: The vessel was armed with a .303-inch Vickers machine gun.
  Fact 0.4: The vessel was armed with four Type D depth charges.
  Fact 0.5: The vessel was commissioned into the RAN on 11 June 1941.
Sentence 1:  It was in service from before the First World War until the 1960s, with air-cooled versions of it on many Allied World War I fighter aircraft.
  Fact 1.0: This item was in service from before the First World War until the 1960s.
  Fact 1.1: Air-cooled versions of this item were on many Allied World War I fighter aircraft.

Retrieved items:
<item 1>
HMAS Narani
HMAS "Narani" was an auxiliary minesweeper operated by the Royal Australian Navy (RAN) during World War II.

 "Narani" was requisitioned from the Illawarra & South Coast Steam Navigation Company as auxiliaries.

 The 381-ton vessel was armed with a 12-pounder 12cwt QF gun, a 20mm Oerlikon cannon, a .303-inch Vickers machine gun, and four Type D depth charges, and was
commissioned into the RAN on 11 June 1941.
</item 1>

<item 2>
Arthur Power
Admiral of the Fleet Sir Arthur John Power (12 April 1889 – 28 January 1960) was a Royal Navy officer.

 He took part in the First World War as a gunnery officer and saw action in the Dardanelles Campaign.

 During the inter-war years he commanded the gunnery school at HMS "Excellent" and then the aircraft carrier HMS "Ark Royal" .

 During the Second World War he played a leading role in the planning for the Allied invasion of Sicily and for the Allied invasion of Italy and then commanded
the naval forces for the actual landing of V Corps at Taranto in Italy in September 1943.

 He went on to be Commander-in-Chief of the East Indies Fleet in the closing stages of the war and conducted naval strikes on the Imperial Japanese Army in
Borneo and Malaya.

 After the War he became Second Sea Lord and Chief of Naval Personnel, Commander-in-Chief, Mediterranean Fleet and then Commander-in-Chief, Portsmouth.
</item 2>

<item 3>
St Vincent-class battleship
The "St Vincent"-class battleships were a group of three dreadnought battleships built for the Royal Navy in the first decade of the 20th century.

 The sister ships spent their entire careers assigned to the Home and Grand Fleets. Aside from participating in the Battle of Jutland in May 1916 and the
inconclusive Action of 19 August several months later, their service during the First World War generally consisted of routine patrols and training in the North
Sea.

 "Vanguard" was destroyed in 1917 by a magazine explosion with the near total loss of her crew.

 The remaining pair were obsolete by the end of the war in 1918, and spent their remaining time either in reserve or as training ships before being sold for
scrap in the early 1920s.
</item 3>

<item 4>
Goalkeeper CIWS
Goalkeeper is a Dutch close-in weapon system (CIWS) introduced in 1979.

 It is an autonomous and completely automatic weapon system for short-range defence of ships against highly maneuverable missiles, aircraft and fast maneuvering
surface vessels.

 Once activated the system automatically undertakes the entire air defense process from surveillance and detection to destruction, including selection of the
next priority target.
</item 4>

<item 5>
Weapon system
Weapon System is a United States military term that designated, along with a weapon system number (e.g., WS-110), military experimental (MX) weapons prior to
official naming (e.g., under a military aircraft designation system.

 Preceded by the first Skunk Works program (MX-813 for the Convair XF-92 in 1946), the earliest "WS" designation was the 1954 WS-117L.

 Circa February 1950, an Air Research and Development Command ""study prepared by Maj Gen Gordon P. Saville ... recommended that a 'systems approach' to new
weapons be adopted "[whereby]" development of a weapon "system" required development of support equipment as well as the actual hardware itself.""
</item 5>

<item 6>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 6>

<item 7>
Vickers machine gun
The Vickers machine gun or Vickers gun is a name primarily used to refer to the water-cooled .303 British (7.7 mm) machine gun produced by Vickers Limited,
originally for the British Army.

 The machine gun typically required a six to eight-man team to operate: one fired, one fed the ammunition, the rest helped to carry the weapon, its ammunition,
and spare parts.

 It was in service from before the First World War until the 1960s, with air-cooled versions of it on many Allied World War I fighter aircraft.
</item 7>

<item 8>
Japanese 20mm Cannon Blockhouse
The Japanese 20mm Cannon Blockhouse is one of many relics of World War II on the island of Saipan in the Northern Mariana Islands.

 It is a concrete blockhouse, semi-circular in shape with a diameter of about 6 m .

 Its walls are 1.22 m thick with four firing ports large enough to accommodate 20mm cannons, originally equipped with steel sliding shutters.

 A steel door 25 mm thick provides access to the structure at the rear, sheltered by a concrete wall and covered defensively by a machine gun port.

 The blockhouse is located near the center of what is locally called Big Agingan Beach (Unai Dankulo Agingan), on the south coast of the island, about 20 m from
the shore.

 It was built in some haste by the Japanese forces defending Saipan in 1944, and was captured by Allied forces early in the Battle of Saipan.
</item 8>

<item 9>
The EA-18G Growler, based on the two-seat F/A-18F Super Hornet, replaced the US Navy’s EA-6B and entered service in 2009; Australia operates 12. US Navy Growler
squadrons include VAQ-138, -209 and -135. Australia’s Amberley is its largest operational airbase, hosting Super Hornet squadrons and other units, including No.
1 Squadron, part of No. 82 Wing. The material
</item 9>

<item 10>
HMS Diomede served between the wars and captured German blockade runner Idarwald in WWII before conversion to a Rosyth training ship and scrapping in 1946.
Rosyth is now a Queen Elizabeth-class carrier integration site; its Goliath crane lifts 1,000 tonnes. A 2012 Royal Marines march commemorated the carrier class,
whose two ships were planned for service from 2017/2020. The text also covers carrier development and losses, China’s catapult-equipped
</item 10>

<item 11>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 11>

<item 12>
AK-630
The AK-630 is a Soviet and Russian fully automatic naval close-in weapon system based on a six-barreled 30 mm rotary cannon.

 In "630", "6" means 6 barrels and "30" means 30 mm.

 It is mounted in an enclosed automatic turret and directed by radar and television detection and tracking.

 The system's primary purpose is defense against anti-ship missiles and other precision guided weapons.

 However it can also be employed against fixed or rotary wing aircraft, ships and other small craft, coastal targets, and floating mines.

 Once operational, this weapon system was rapidly adopted, with up to 8 units installed in every new Soviet warship (from mine-hunters to aircraft carriers),
and hundreds produced in total.
</item 12>

<item 13>
No. 82 Wing RAAF
No. 82 Wing is the strike and reconnaissance wing of the Royal Australian Air Force (RAAF).

 It is headquartered at RAAF Base Amberley, Queensland.

 Coming under the control of Air Combat Group, the wing operates F/A-18F Super Hornet multirole fighters and Pilatus PC-9 forward air control aircraft.

 Its units include Nos. 1 and 6 Squadrons, operating the Super Hornet, and No. 4 Squadron, operating the PC-9.
</item 13>

<item 14>
List of sunken aircraft carriers
With the advent of heavier-than-air flight, the aircraft carrier has become a decisive weapon at sea.

 In 1911 aircraft began to be successfully launched and landed on ships with the successful flight of a Curtiss Pusher aboard the USS "Pennsylvania".

 The British Royal Navy pioneered the first aircraft carrier as floatplanes, as flying boats under performed compared to traditional land based aircraft.

 The first true aircraft carrier was the HMS "Argus" , launched in late 1917 with a complement of 20 aircraft, a flight deck of 550 ft and 68 ft wide.

 The last aircraft carrier sunk in wartime was the Japanese carrier "Amagi", in Kure Harbour in July 1945.

 The greatest loss of life was the 2,046 killed on the "Akitsu Maru"—a converted passenger liner with a small flight deck, carrying the Imperial Japanese Army's
64th Infantry Regiment.
</item 14>

<item 15>
Type 002 aircraft carrier
The Type 002 aircraft carrier is a second generation Chinese aircraft carrier design.

 The ship will be the first Chinese aircraft carrier to be equipped with a catapult.

 According to the latest report, the construction of this carrier has been rescheduled for a decision on the catapults, where the latest competition results
suggested that steam catapults will be used in the Type 002 aircraft carrier.

 The addition of aircraft catapult will give China the ability to launch various fixed wing support aircraft like airborne early warning (AEW) and carrier
onboard delivery aircraft.

 Fighters can also be launched at full combat load and reach its full potential unlike current Type 001 aircraft carriers operated by Chinese navy.
</item 15>

<item 16>
HMS Illustrious (87)
HMS "Illustrious" was the lead ship of her class of aircraft carriers built for the Royal Navy before World War II.

 Her first assignment after completion and working up was with the Mediterranean Fleet, in which her aircraft's most notable achievement was sinking one Italian
battleship and badly damaging two others during the Battle of Taranto in late 1940.

 Two months later the carrier was crippled by German dive bombers and was repaired in the United States.

 After sustaining damage on the voyage home in late 1941 by a collision with her sister ship "Formidable" , "Illustrious" was sent to the Indian Ocean in early
1942 to support the invasion of Vichy French Madagascar (Operation Ironclad).

 After returning home in early 1943, the ship was given a lengthy refit and briefly assigned to the Home Fleet.

 She was transferred to Force H for the Battle of Salerno in mid-1943 and then rejoined the Eastern Fleet in the Indian Ocean at the beginning of 1944.
</item 16>

<item 17>
USNS Mission Santa Barbara (T-AO-131)
SS "Mission Santa Barbara" was a Type T2-SE-A2 tanker built for the United States Maritime Commission during World War II.

 After the war she was acquired by the United States Navy as USS "Mission Santa Barbara" (AO-131).

 Later the tanker transferred to the Military Sea Transportation Service as USNS "Mission Santa Barbara" (T-AO-131).

 She was a member of the "Mission Buenaventura"-class oiler and was named for Mission Santa Barbara in Santa Barbara, California.
</item 17>

<item 18>
Pershing II
The Pershing II Weapon System was a solid-fueled two-stage ballistic missile designed and built by Martin Marietta to replace the Pershing 1a Field Artillery
Missile System as the United States Army's primary nuclear-capable theater-level weapon.

 The U.S. Army replaced the Pershing 1a with the Pershing II Weapon System in 1983 while the German Air Force retained Pershing 1a until all Pershings were
eliminated in 1991.

 The U.S. Army Missile Command (MICOM) managed the development and improvements while the Field Artillery Branch deployed the systems and developed tactical
doctrine.
</item 18>

<item 19>
The Vickers was a British water-cooled .303 machine gun, crew-served and used from before WWI into the 1960s. Dutch Goalkeeper (1979) is an autonomous
ship-defense CIWS; Soviet/Russian AK-630 uses a radar-directed six-barrel 30 mm cannon. Czech ČZ 2000 prototype rifle, carbine and LMG project was discontinued
in 2007. Pershing II replaced U.S. Pershing 1a
</item 19>

<item 20>
SWARM
The SWARM Remote Weapon System (Stabilised Weapon And Reconnaissance Mount) is a fully armored remote weapon system designed and built by the Thales Group in
Glasgow, Scotland.

 The SWARM system consists of two main assemblies: the Gun Processing and Interface Unit (GPIU), which is operated inside the vehicle, and the external Weapon
and Sensor Platform (WASP).

 It can fire a variety of weapons, and utilize multiple sensors.

 On the US Marine Corps' Gladiator Tactical Unmanned Ground Vehicle (TUGV), it is equipped with a 7.62 mm M240 and day/night sensors.
</item 20>
=== END ITEM id=955ea61f5df9a7b8 ===

=== ITEM id=06f71b0deeb5d879 ===
Gold sentences and facts:
Sentence 0: The video takes place with the band and the album 's two protagonists Christian ( Josh Boswell ) and Gloria ( Lisa Stelly ) taking refuge in a white room after robbing a bank . The police arrive outside the room and open fire through the window , to the couple 's terror . As bullets rain through the room , the band continues playing . Gloria picks up the phone and throws it into a fish tank . As the bullets continue to fly and tear apart the room , Christian and Gloria become calm and walk toward each other , unharmed by the bullets . They embrace and kiss as the room goes dark , recreating the 21st Century Breakdown cover art . As the song ends , the room lights up again , and they are still uninjured . After the room lights up , there are various shots of destruction in the room , including a shot of some of the writing on the walls . The writing includes an excerpt of the lyrics to `` 21 Guns '' , as well as those of the song `` See The Light '' which also appears on `` 21st Century Breakdown '' . The video may represent the meaning of the song in the 21st Century Breakdown story .
  Fact 0.0: The video features the band
  Fact 0.1: The video features the album's two protagonists, Christian and Gloria
  Fact 0.2: Christian is played by Josh Boswell
  Fact 0.3: Gloria is played by Lisa Stelly
  Fact 0.4: Christian and Gloria take refuge in a white room after robbing a bank
  Fact 0.5: The police arrive outside the room and open fire through the window
  Fact 0.6: The police fire to the couple's terror
  Fact 0.7: As bullets rain through the room, the band continues playing
  Fact 0.8: Gloria picks up the phone and throws it into a fish tank
  Fact 0.9: As the bullets continue to fly and tear apart the room, Christian and Gloria become calm
  Fact 0.10: Christian and Gloria walk toward each other, unharmed by the bullets
  Fact 0.11: Christian and Gloria embrace and kiss as the room goes dark
  Fact 0.12: The embrace and kiss recreate the 21st Century Breakdown cover art
  Fact 0.13: As the song ends, the room lights up again
  Fact 0.14: Christian and Gloria are still uninjured when the room lights up
  Fact 0.15: After the room lights up, there are various shots of destruction in the room
  Fact 0.16: The shots include a shot of some of the writing on the walls
  Fact 0.17: The writing includes an excerpt of the lyrics to 21 Guns
  Fact 0.18: The writing also includes lyrics of the song See The Light
  Fact 0.19: The song See The Light also appears on 21st Century Breakdown
  Fact 0.20: The video may represent the meaning of the song in the 21st Century Breakdown story

Retrieved items:
<item 1>
21 Guns (song)
It became available for download on the music video game series Rock Band on July 7 , 2009 , along with the songs `` East Jesus Nowhere '' and `` Know Your
Enemy . The song was featured in episode 6 of The Vampire Diaries . The song is featured in the video game Green Day : Rock Band and is downloadable content for
the Rock Band series . A live version was also released on 21 Guns Live EP in September 2009 . Music video A music video was directed by Marc Webb and filmed in
Los Angeles on June 6 , 2009 . It premiered on MySpace on Monday , June 22 , 2009 at midnight EDT . A shorter version of the video also exists , which is set to
the radio edit of the song . It is the third Green Day video to feature touring guitarist Jason White performing with the band , following `` Wake Me Up When
September Ends '' and `` Working Class Hero '' . He is also seen briefly in the music videos for `` When I Come Around '' and `` Jesus of Suburbia '' but he is
not performing with the band .
</item 1>

<item 2>
Green Day and the American Idiot Broadway cast recorded two versions of “21 Guns.” The first, featuring Billie Joe Armstrong, was released digitally in December
2009; a cast version with Stark Sands, John Gallagher Jr., and Michael Esper on solo vocals followed in 2010. Armstrong performed it at the 2010 Grammys. Green
Day’s 2009 live EP included “21 Guns,” “Welcome to Paradise,” “Brain Stew/Jaded,” and “F.O.D.”
</item 2>

<item 3>
21 Guns (song)
Jump up ^ Montgomery , James ( February 12 , 2009 ) . `` We Preview Green Day 's 21st Century Breakdown -- News Story '' . MTV . Retrieved June 16 , 2012 . Jump
up ^ Moriarty , Colin ( May 18 , 2009 ) . `` Green Day : 21st Century Breakdown Review '' . IGN . Archived from the original on April 1 , 2012 . Retrieved June
16 , 2012 . Jump up ^ Richardson , Jordan ( May 10 , 2009 ) . `` Music Review : Green Day -- 21st Century Breakdown -- Page 2 '' . Blogcritics . Archived from
the original on April 14 , 2013 . Retrieved June 16 , 2012 . Jump up ^ Nassim , Mayer ( July 12 , 2009 ) . `` Green Day : ' 21 Guns ' -- Music Singles Review --
Digital Spy '' . Digital Spy . Retrieved June 16 , 2012 .
</item 3>

<item 4>
Green Day’s “21 Guns,” addressing patriotism, was released as the second single from *21st Century Breakdown*. Issued digitally on May 25, 2009, and on CD and
clear 7-inch vinyl July 14, it also appeared in *Transformers: Revenge of the Fallen*. The song peaked at No. 22 on the Billboard Hot 100, No. 3 in New Zealand,
and No. 36 in the UK; it earned Platinum certifications in the
</item 4>

<item 5>
21 Guns (song)
Digital Spy . Retrieved June 16 , 2012 . Jump up ^ Downer , Adam ( May 11 , 2009 ) . `` Green Day 21st Century Breakdown '' . Sputnikmusic . Archived from the
original on May 19 , 2009 . Retrieved May 13 , 2009 . Jump up ^ `` Green Day -- 21 Guns '' . charts.org.nz . September 22 , 2009 . Retrieved September 22 , 2009
. Jump up ^ `` September 13 , 2009 : New Zealand Gold Certification '' . radioscope.net.nz . Archived from the original on July 24 , 2011 . Retrieved September
22 , 2009 . Jump up ^ `` Italian single certifications -- Green Day -- 21 Guns '' ( in Italian ) . Federazione Industria Musicale Italiana . Jump up ^ `` FMQB :
Radio Industry News ... '' FMQB . Archived from the original on September 21 , 2013 . Retrieved June 16 , 2012 .
</item 5>

<item 6>
21 Guns (song)
British Phonographic Industry . Enter 21 Guns in the search field and then press Enter . Jump up ^ `` American single certifications -- Green Day -- 21 Guns ''
. Recording Industry Association of America . Retrieved October 13 , 2015 . If necessary , click Advanced , then click Format , then select Single , then click
SEARCH External links Lyrics of this song at MetroLyrics ( hide ) Green Day Billie Joe Armstrong Mike Dirnt Tré Cool Jason White John Kiffmeyer Studio albums 39
/ Smooth Kerplunk Dookie Insomniac Nimrod Warning American Idiot 21st Century Breakdown ¡ Uno ! ¡ Dos ! ¡ Tré ! Revolution Radio Live albums Live Tracks Tune In
, Tokyo ... Bullet in a Bible Awesome as Fuck Compilation albums 1,039 / Smoothed Out Slappy Hours International Superhits ! Shenanigans Green Day Demolicious
Greatest Hits : God 's Favorite Band EPs 1,000 Hours Slappy Sweet Children Last Night on Earth : Live in Tokyo Singles `` Longview '' `` Welcome to Paradise ''
`` Basket Case '' `` When I Come Around '' `` She '' `` J.A.R. '' `` Geek
</item 6>

<item 7>
21 Guns (song)
21 Guns ( song ) - wikipedia 21 Guns ( song ) Jump to : navigation , search `` 21 Guns '' Single by Green Day from the album 21st Century Breakdown Released May
25 , 2009 ( digital download ) July 14 , 2009 ( CD single ) Format Digital download , CD single , vinyl Recorded 2008 Genre Alternative rock Length 5 : 21 Label
Reprise Songwriter ( s ) Billie Joe Armstrong , David Bowie , Mike Dirnt , and Tré Cool Producer ( s ) Butch Vig and Green Day Green Day singles chronology ``
Know Your Enemy '' ( 2009 ) `` 21 Guns '' ( 2009 ) `` East Jesus Nowhere '' ( 2009 ) `` Know Your Enemy '' ( 2009 ) `` 21 Guns '' ( 2009 ) `` East Jesus Nowhere
'' ( 2009 ) Audio sample file help `` 21 Guns '' is a song by American punk rock band Green Day . It was released as the second single from their eighth album ,
21st Century Breakdown .
</item 7>

<item 8>
21 Guns (song)
Title Length 1 . `` 21 Guns '' 5 : 21 2 . `` Favorite Son '' ( Green Day 's contribution to the Rock Against Bush Vol. 2 compilation ) 2 : 13 3 . `` 21 Guns ''
( Studio 880 version ) 5 : 17 CD single / 7 '' single No . Title Length 1 . `` 21 Guns '' 5 : 21 2 . `` Favorite Son '' ( From `` Rock Against Bush Vol. 2 '' )
2 : 13 Promo CD No . Title Length 1 . `` 21 Guns '' ( Radio Edit ) 4 : 37 Musical cast version : Digital download / CD single No . Title Length 1 . `` 21 Guns
'' ( Green Day with the cast of American Idiot version ) 4 : 41 21 Guns EP No . Title Length 1 . `` 21 Guns '' ( Green Day with the cast of American Idiot
version ) 4 : 41 2 . `` 21 Guns '' ( Original version ) 5 : 21 3 .
</item 8>

<item 9>
“21 Guns” is a Green Day rock ballad released as a 2009 single, with the original version running 5:21. Releases included “Favorite Son,” a Studio 880 version,
and a 4:37 radio edit; a cast version with the *American Idiot* musical cast runs 4:41. The song was written by Billie Joe Armstrong and Mike Dirnt, produced by
Butch Vig, and reached number one in Poland.
</item 9>

<item 10>
21 Guns (song)
The video was released February 1 . The second version of the song with the cast of American Idiot features Stark Sands , John Gallagher Jr. , and Michael Esper
singing their respective solos instead of Armstrong . It was performed with Armstrong singing lead male vocals at the 52nd Grammy Awards . Live EP 21 Guns Live
EP EP by Green Day Released September 4 , 2009 Recorded July 25 , 2009 in Albany , New York ; July 28 , 2009 Madison Square Garden , New York Genre Pop punk ,
punk rock , alternative rock Length 17 : 52 Label Reprise Producer Green Day Green Day released a live EP for the song including live performances of `` Welcome
to Paradise '' , `` Brain Stew / Jaded '' and `` F.O.D. '' recorded live in Albany , New York and Madison Square Garden . This EP was released on the Australian
iTunes store , Amazon UK , and Napster . Track listing Original version : Digital download / Maxi CD No . Title Length 1 . `` 21 Guns '' 5 : 21 2 .
</item 10>

<item 11>
21 Guns (song)
The video may represent the meaning of the song in the 21st Century Breakdown story . Musical cast version `` 21 Guns '' Single by Green Day and the cast of
American Idiot from the album American Idiot : The Original Broadway Cast Recording B - side `` Like a Rolling Stone ( Bob Dylan Cover ) '' Released December 3
, 2009 Format Digital download , CD single Recorded 2009 Genre Alternative rock Length 4 : 41 Label Reprise Songwriter ( s ) Billie Joe Armstrong , David Bowie
, Mike Dirnt , and Tré Cool Producer ( s ) Green Day Green Day and the cast of American Idiot singles chronology `` 21 Guns '' ( 2009 ) `` When It 's Time '' (
2010 ) `` 21 Guns ( Musical Cast Version ) '' ( 2010 ) `` When It 's Time '' ( 2010 ) Green Day has recorded two versions of `` 21 Guns '' with the cast of
American Idiot . The recording was produced by Billie Joe Armstrong . The recording with Armstrong singing the male solo parts was released on December 3 to
Spinner.com and also released for digital download on December 22 .
</item 11>

<item 12>
21 Guns (song)
Retrieved June 16 , 2012 . Jump up ^ `` Green Day -- 21 Guns ( CD ) at Discogs '' . Discogs . Retrieved June 16 , 2012 . Jump up ^ `` Transformers : Revenge of
the Fallen Soundtrack '' . digiRAMA . Archived from the original on June 29 , 2009 . Retrieved July 12 , 2010 . Jump up ^ `` MTV Games , Harmonix & Warner Bros.
/ Reprise Records Partner With Green Day to Bring Their Music Exclusively to Rock Band / / News / / Rock Band '' . Rockband.com . Retrieved August 21 , 2009 .
Jump up ^ `` SkinnyLove21 's Journal -- The Vampire Diaries Soundtrack , Season 1 '' . last.fm. April 16 , 2010 . Archived from the original on August 18 , 2010
. Retrieved July 12 , 2010 . Jump up ^ `` '' 21 Guns '' -- Green Day `` . rockband.com . Archived from the original on April 25 , 2010 .
</item 12>

<item 13>
21 Guns (song)
Frustrators The Lookouts The Big Cats The Influents Related articles Discography List of songs Awards and nominations Adeline Records Cigarettes and Valentines
Money Money 2020 Stop Drop and Roll ! ! ! American Edit Green Day 's American Idiot soundtrack Green Day : Rock Band songs ¡ Cuatro ! Foreverly Book Portal
Retrieved from `` https://en.wikipedia.org/w/index.php?title=21_Guns_(song)&oldid=820470590 '' Categories : 2000s ballads 2009 singles Green Day songs Rock
ballads Songs written by Billie Joe Armstrong Song recordings produced by Butch Vig Music videos directed by Marc Webb Songs written by Mike Dirnt 2008 songs
2009 songs Number - one singles in Poland Reprise Records singles Hidden categories : CS1 Italian - language sources ( it ) Wikipedia pages semi-protected from
banned users Use mdy dates from March 2012 Articles with hAudio microformats All articles with unsourced statements Articles with unsourced statements from
October 2010 Music infoboxes with deprecated parameters Singlechart usages for Australia Singlechart usages for Austria Singlechart usages for Flanders
Singlechart usages for
</item 13>

<item 14>
21 Guns (song)
GreenDay.com . November 13 , 2009 . Archived from the original on April 13 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` Press Release '' . GreenDay.com .
December 2 , 2009 . Archived from the original on June 8 , 2011 . Retrieved July 12 , 2010 . Jump up ^ Officially released video Green Day -- 21 Guns ( Cast
Version ) on YouTube Jump up ^ `` Get The New 21 Guns EP In Itunes Now '' . GreenDay.com . February 2 , 2010 . Archived from the original on June 8 , 2011 .
Retrieved July 12 , 2010 . Jump up ^ `` Australian-charts.com -- Green Day -- 21 Guns '' . ARIA Top 50 Singles . Retrieved October 27 , 2017 . Jump up ^ ``
Austriancharts.at -- Green Day -- 21 Guns '' ( in German ) . Ö3 Austria Top 40 . Retrieved October 27 , 2017 .
</item 14>

<item 15>
The references document Green Day’s “21 Guns”: a GreenDay.com page (November 13, 2009), a press release (December 2, 2009), the official “Cast Version” video on
YouTube, and the 21 Guns EP’s iTunes release (February 2, 2010). They also cite the song’s Australian and Austrian chart listings, accessed October 27, 2017.
</item 15>

<item 16>
“21 Guns” is a Green Day alternative-rock song from their eighth album, *21st Century Breakdown*, and its second single. Recorded in 2008 and produced by Butch
Vig and the band, it was released digitally on May 25, 2009, and on CD July 14. The song appeared in *The Vampire Diaries* and Green Day: Rock Band, and as
downloadable content for the *Rock Band* series. Marc Webb directed its Los Angeles-fil
</item 16>

<item 17>
21 Guns (song)
Top 40 Singles . Retrieved October 27 , 2017 . Jump up ^ `` Green Day -- 21 Guns . Polish Singles Chart '' . Jump up ^ `` Spanishcharts.com -- Green Day -- 21
Guns '' Canciones Top 50 . Retrieved October 27 , 2017 . Jump up ^ `` Swedishcharts.com -- Green Day -- 21 Guns '' . Singles Top 100 . Retrieved October 27 ,
2017 . Jump up ^ `` Swisscharts.com -- Green Day -- 21 Guns '' . Swiss Singles Chart . Retrieved October 27 , 2017 . Jump up ^ `` Green Day : Artist Chart
History '' . Official Charts Company . Retrieved October 27 , 2017 . Jump up ^ `` Green Day Chart History ( Hot 100 ) '' . Billboard . Retrieved October 27 ,
2017 . Jump up ^ `` Green Day Chart History ( Pop Songs ) '' . Billboard . Retrieved October 27 , 2017 . Jump up ^ `` Green Day Chart History ( Adult Pop Songs
) '' . Billboard .
</item 17>

<item 18>
21 Guns (song)
rockband.com . Archived from the original on April 25 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Live EP '' . GreenDay.com . September 20 , 2009 .
Archived from the original on April 13 , 2010 . Retrieved July 12 , 2010 . Jump up ^ `` 21 Guns Video '' . Green Day.com . June 5 , 2009 . Archived from the
original on June 8 , 2011 . Retrieved July 12 , 2010 . Jump up ^ `` 2009 MTV Video Music Awards Winners '' . MTV . Retrieved July 12 , 2010 . Jump up ^ `` Green
Day -- making of 21 Guns video '' . MySpace Video . June 23 , 2009 . Archived from the original on July 2 , 2009 . Retrieved July 12 , 2010 . Jump up ^ `` Press
Release '' . GreenDay.com . November 13 , 2009 .
</item 18>

<item 19>
Green Day’s “21 Guns,” an anti-war arena-rock ballad about patriotism, was the second single from *21st Century Breakdown*. Written by Billie Joe Armstrong and
Mike Dirnt, produced by Butch Vig, it was released digitally in May 2009 and on CD in July. It appeared in *Transformers: Revenge of the Fallen*, *The Vampire
Diaries*, and *Rock Band*. The song reached No. 22 on the US Billboard Hot 100 and No
</item 19>

<item 20>
Green Day’s “21 Guns,” written by Billie Joe Armstrong, is an anti-war arena-rock ballad framed around a 21-gun salute. Critics compared its soaring chorus and
mix of acoustic guitar and electric riffing to “All the Young Dudes,” “Africa,” “Telephone Line,” and “Boulevard of Broken Dreams.” Many praised it as a
standout, emotionally powerful protest song and highlighted Armstrong’s vocal performance; one reviewer dismissed it as a poor John Lennon imitation. It peaked
at
</item 20>
=== END ITEM id=06f71b0deeb5d879 ===

=== ITEM id=bcb242e830d13a9b ===
Gold sentences and facts:
Sentence 0: There are several major additional characters introduced by the television series and numerous narrative details and the plotline differ radically from the source novel . For example , the planned Nazi pre-emptive nuclear strike on Japan , `` Operation Dandelion , '' is apparently being prevented only by Hitler 's personal refusal to authorise it , leading Heydrich and the faction demanding pre-emptive war to plot the Führer 's assassination . In addition , Hawthorne Abendsen does not appear in the first season of the television version and The Grasshopper Lies Heavy is a series of newsreel films depicting multiple alternative realities rather than a novel ( although this idea may actually be borrowed from Dick 's later novel Valis which features a mysterious film depicting yet another dystopian alternative history of the USA ) . As of the Season 1 finale , these films are being tracked down by SS agents like Blake for dispatch to Hitler for an as - yet - unknown purpose .
  Fact 0.0: The television series introduces several major additional characters.
  Fact 0.1: The narrative details of the television series differ radically from the source novel.
  Fact 0.2: The plotline of the television series differs radically from the source novel.
  Fact 0.3: In the television series, the planned Nazi pre-emptive nuclear strike on Japan, 'Operation Dandelion', is apparently being prevented only by Hitler's personal refusal to authorise it.
  Fact 0.4: Hitler's refusal to authorise Operation Dandelion leads Heydrich and the faction demanding pre-emptive war to plot the Führer's assassination.
  Fact 0.5: Hawthorne Abendsen does not appear in the first season of the television version.
  Fact 0.6: In the television version, The Grasshopper Lies Heavy is a series of newsreel films depicting multiple alternative realities.
  Fact 0.7: In the television version, The Grasshopper Lies Heavy is not a novel.
  Fact 0.8: The idea of The Grasshopper Lies Heavy as newsreel films may actually be borrowed from Dick's later novel Valis.
  Fact 0.9: The novel Valis features a mysterious film depicting yet another dystopian alternative history of the USA.
  Fact 0.10: As of the Season 1 finale, these films are being tracked down by SS agents like Blake.
  Fact 0.11: The films are being tracked down for dispatch to Hitler.
  Fact 0.12: The films are being dispatched to Hitler for an as-yet-unknown purpose.

Retrieved items:
<item 1>
The Man in the High Castle
In addition , Hawthorne Abendsen does not appear in the first season of the television version and The Grasshopper Lies Heavy is a series of newsreel films
depicting multiple alternative realities rather than a novel ( although this idea may actually be borrowed from Dick 's later novel Valis which features a
mysterious film depicting yet another dystopian alternative history of the USA ) . As of the Season 1 finale , these films are being tracked down by SS agents
like Blake for dispatch to Hitler for an as - yet - unknown purpose . In season two we see a map on John Smith 's wall of the world . From this map we can see
that Japan controls the entirety of the Pacific Ocean and most of the Asian continent , including China , India and half of Russia . Japan is also shown to
control Australia , New Zealand , western Canada , Alaska and , all pacific states in the USA . We also see that that the Japanese Empire controls the Yucatán
Peninsula and South American countries like Chile . In contrast , Nazi Germany is shown as controlling all of Europe , Africa and the Middle East .
</item 1>

<item 2>
The Man in the High Castle
Yakima Herald . Retrieved March 28 , 2017 . Jump up ^ Andreeva , Nellie ( July 24 , 2014 ) . `` Amazon Studios Adds Drama ' The Man In The High Castle ' ,
Comedy ' Just Add Magic ' To Pilot Slate '' . Deadline . Retrieved January 10 , 2016 . Jump up ^ `` The Man in the High Castle : Season 1 , Episode 1 '' .
Amazon.com . Retrieved January 17 , 2015 . Jump up ^ `` The Man in the High Castle '' . Internet Movie Database . Retrieved January 18 , 2015 . Jump up ^ Lewis
, Hilary ( February 18 , 2015 ) . `` Amazon Orders 5 New Series Including ' Man in the High Castle ' '' . The Hollywood Reporter . Retrieved December 10 , 2015
. Jump up ^ Robertson , Adi ( February 18 , 2015 ) . `` Amazon green - lights The Man in the High Castle TV series '' . The Verge . Retrieved December 10 , 2015
.
</item 2>

<item 3>
The Man in the High Castle
The Nazis have drained the Mediterranean to make room for farmland , developed and used the hydrogen bomb , and designed rockets for extremely fast travel
across the world as well as space , having colonized the Moon , Venus , and Mars . The novel is set mostly in San Francisco in the P.S.A. ; here , Chinese
residents first appear in the novel as second - class citizens and black people as slaves . The secondary setting of the novel is the Rocky Mountains States ,
namely the cities of Cañon City , Denver and Cheyenne . Plot summary ( edit ) In 1962 , fifteen years after Imperial Japan and Nazi Germany have won World War
II , Robert `` Bob '' Childan owns an Americana antique shop in San Francisco , California ( located in the Japanese - occupied Pacific States of America ) ,
which is most commonly frequented by the Japanese , who make a fetish of romanticized American cultural artifacts . Childan is contacted by Nobusuke Tagomi , a
high - ranking Japanese trade official , who is seeking a gift to impress a visiting Swedish industrialist named Baynes .
</item 3>

<item 4>
The Man in the High Castle
The pilot episode was released by Amazon Studios on January 15 , 2015 , and was Amazon 's `` most watched pilot ever '' according to Amazon Studios ' vice
president , Roy Price . On February 18 , 2015 , Amazon green - lit the series . The show became available for streaming on November 20 , 2015 . The television
series diverges from the novel in many significant respects . Both the Pacific States of America and the Eastern American puppet state appear to be mere
provinces of the Japanese and German empires without any apparent autonomous ( even quisling ) government institutions whatsoever . The Rocky Mountain States
become an anarchic Neutral Zone . World War II appears to have ended following the destruction of Washington , D.C. with an atomic bomb , rather than a land
invasion as in the book . As for Hitler , while elderly , he is apparently mostly hale in his Season 1 finale appearance , though other characters elsewhere in
the season do reference his supposed physical infirmity .
</item 4>

<item 5>
The Man in the High Castle
In the novel , the Italian Empire is a minor power that controls North Africa and the Middle East ; in the series , however , it is shown through maps that
these territories are part of the Nazi Empire , suggesting that either the Italian Empire was annexed after the war or is self - governing within the Reich .
Characters from the book that do appear are in most cases far more fleshed out with deeper and sometimes rather different backstories than their novel originals
. For instance , Wegener is a Standartenführer in the SS , rather than a naval captain ( and oddly there are no German military or naval -- as opposed to SS --
personnel depicted anywhere in the first season ) . Rather than being a member of an organized internal resistance ( and despite his relatively low rank )
Wegener is a close personal confidante of Hitler and his disillusionment with the regime appears to be largely personal . Juliana and Frank are unmarried , but
living together , rather than divorced and separated . Frank has a sister , nephew and niece , although they are killed early in the series , and this propels
him into a more active role in relation to the resistance .
</item 5>

<item 6>
The Man in the High Castle
Soon , Joseph Goebbels is announced as the new German Chancellor . Baynes and Tagomi finally meet their Japanese contact as two agents of the Nazi secret police
, the Sicherheitsdienst ( SD ) , close in to arrest Baynes , who is actually revealed to be a Nazi defector named Rudolf Wegener . Wegener warns his contact , a
famed Japanese general , of Operation Dandelion , an upcoming Goebbels - approved plan for the Nazis to surprise - attack the Japanese Home Islands , in order
to obliterate them in one swift stroke . As Frink is elsewhere exposed as a Jew and arrested , Wegener and Tagomi are confronted by the SD agents , both of whom
Tagomi shoots dead with an antique American pistol . Back in Colorado , Joe abruptly changes his appearance and mannerisms before the trip to the High Castle ,
leading Juliana to deduce that he intends to actually murder Abendsen . Joe confirms this , revealing himself to be an undercover Swiss Nazi assassin . Juliana
mortally wounds Joe and drives off to warn Abendsen of the threat to his life .
</item 6>

<item 7>
The Man in the High Castle
Contents ( hide ) 1 Synopsis 1.1 Background 1.2 Plot summary 2 The Grasshopper Lies Heavy 3 Inspirations 4 Reception 5 Adaptations 5.1 Audiobook 5.2 Television
6 Incomplete sequel 7 See also 8 References 9 Further reading 10 External links Synopsis ( edit ) Fictional map of the world after the Axis victory Briefly ,
The Man in the High Castle is a `` fictional picture of a world divided by Germany and Japan , victors of the second World War '' . Background ( edit ) In the
novel 's alternate history , U.S. President Franklin D. Roosevelt was assassinated by Giuseppe Zangara in 1934 leading to the continuation of the Great
Depression and U.S. isolationism during the opening of World War II . Adolf Hitler led Nazi Germany to conquer most of Europe and the Soviet Union , murdering
Jews , Roma , Slavs , and other groups . Meanwhile , Imperial Japan occupied China , before taking control of India and Oceania . The Nazis then helped Italy
conquer most of Africa . As Japan invaded the U.S.
</item 7>

<item 8>
The Man in the High Castle
Wegener flies back to Germany where upon landing learns that Reinhard Heydrich ( a member of the anti-Dandelion faction ) has launched a coup against Goebbels ,
possibly installing himself as Chancellor . Meanwhile , Tagomi remains shaken by the shootout and goes to Childan to sell back the gun he used in the fight ;
however , instead , sensing the energy from one of Frink 's jewelery items , Tagomi impulsively buys it from Childan , before undergoing a spiritually intense
ambiguous moment where he momentarily perceives an alternative - history version of San Francisco . Later , Tagomi on a whim forces the German authorities to
release Frink , whom Tagomi has never met and does not know is the maker of the jewelery . Juliana soon has her own spiritual experience when she arrives in
Cheyenne . There , she discovers that Abendsen now lives in a normal house with his family , having left behind the High Castle due to a change of outlook ; he
no longer preoccupies himself with thoughts that he might soon be assassinated .
</item 8>

<item 9>
The Man in the High Castle
Frink reveals that the Wyndam - Matson Corporation has been supplying Childan with counterfeit antiques , which effectively works to blackmail Wyndam - Matson
for money to finance Frink 's new jewelry venture . Tagomi and Baynes meet , but Baynes repeatedly delays any real business as they await an expected third
party from Japan . Suddenly , the public receives news of the death of the recently ill Chancellor of Germany , Martin Bormann . Childan tentatively , on
consignment , takes some of Frink 's `` authentic '' new metalwork and attempts to curry favor with a Japanese client , who surprisingly considers Frink 's
jewellery immensely spiritually alive . Juliana and Joe take a road trip to Denver , Colorado , and Joe impulsively decides they should go on a side - trip to
meet the mysterious Hawthorne Abendsen , author of The Grasshopper Lies Heavy , who supposedly lives in a guarded fortress - like estate called the `` High
Castle '' in Cheyenne , Wyoming . Soon , Joseph Goebbels is announced as the new German Chancellor .
</item 9>

<item 10>
The Man in the High Castle
Childan 's store is stocked in part with antiques from the Wyndam - Matson Corporation , a metalworking company . Frank Frink ( formerly Fink ) , a secretly
Jewish -- American veteran of World War II , has just been fired from the Wyndam - Matson factory , when he agrees to join a former coworker to begin a
handcrafted jewelry business . Meanwhile , Frink 's ex-wife , Juliana , works as a judo instructor in Cañon City , Colorado ( in the neutral buffer zone of
Mountain States ) , where she begins a sexual relationship with an Italian truck driver and ex-soldier , Joe Cinnadella . Throughout the book , many of these
characters frequently make important decisions using prophetic messages they interpret from the I Ching . Many characters are also reading a widely banned yet
extremely popular new novel , The Grasshopper Lies Heavy , which depicts an alternate history in which the Allies won World War II , a concept that amazes and
intrigues its readers .
</item 10>
=== END ITEM id=bcb242e830d13a9b ===
