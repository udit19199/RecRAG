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

=== ITEM id=6ecaa5e3d0c1ba78 ===
Gold sentences and facts:
Sentence 0: Due to the high salinity , very few fish species can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish .
  Fact 0.0: Due to the high salinity, very few fish species can tolerate living in the Salton Sea.
  Fact 0.1: Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution.
  Fact 0.2: Other freshwater fish species live in the rivers and canals that feed the Salton Sea.
  Fact 0.3: Threadfin shad live in the rivers and canals that feed the Salton Sea.
  Fact 0.4: Carp live in the rivers and canals that feed the Salton Sea.
  Fact 0.5: Red shiner live in the rivers and canals that feed the Salton Sea.
  Fact 0.6: Channel catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.7: White catfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.8: Largemouth bass live in the rivers and canals that feed the Salton Sea.
  Fact 0.9: Mosquitofish live in the rivers and canals that feed the Salton Sea.
  Fact 0.10: Sailfin molly live in the rivers and canals that feed the Salton Sea.
  Fact 0.11: Desert pupfish live in the rivers and canals that feed the Salton Sea.
  Fact 0.12: Desert pupfish are vulnerable.

Retrieved items:
<item 1>
Salton Sea
1 Past efforts and proposals for a sea level canal 3.1. 2 State restoration plan 4 Earthquake geology 5 Water temperature 6 In popular culture 7 See also 8
References 9 Further reading 10 External links History ( edit ) The area was once part of a vast inland sea that covered a large area of Southern California .
Geologists estimate that for three million years , at least through all the years of the Pleistocene glacial age , a large delta was deposited by the Colorado
River in the southern region of the Imperial Valley . Eventually , the delta reached the western shore of the Gulf of California , creating a barrier that
separated the area of the Salton Sea from the northern reaches of the Gulf . Were it not for this barrier the entire Salton Sink along with the Imperial Valley
would be submerged as the Gulf would extend as far north as Indio . Since the exclusion of the ocean , the Salton Basin has over the ages been alternately a
freshwater lake , an increasingly saline endorheic lake , and a dry desert basin , depending on river flows and the balance between inflow and evaporative loss
.
</item 1>

<item 2>
Salton Sea
Contra Costa Del Norte El Dorado Fresno Glenn Humboldt Imperial Inyo Kern Kings Lake Lassen Los Angeles Madera Marin Mariposa Mendocino Merced Modoc Mono
Monterey Napa Nevada Orange Placer Plumas Riverside Sacramento San Benito San Bernardino San Diego San Francisco San Joaquin San Luis Obispo San Mateo Santa
Barbara Santa Clara Santa Cruz Shasta Sierra Siskiyou Solano Sonoma Stanislaus Sutter Tehama Trinity Tulare Tuolumne Ventura Yolo Yuba Most populous cities Los
Angeles San Diego San Jose San Francisco Fresno Sacramento Long Beach Oakland Bakersfield Anaheim Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Salton_Sea&oldid=836852484 '' Categories : Salton Sea Endorheic lakes of California Lakes of Imperial County ,
California Lakes of Riverside County , California Lakes of the Great Basin Saline lakes Shrunken lakes Coachella Valley Imperial Valley Disasters in California
Engineering failures Environment of California Environmental disasters in the United States Geography of the Colorado Desert Important Bird Areas of California
Natural history of Imperial County , California Tourist attractions in Imperial County ,
</item 2>

<item 3>
Salton Sea
`` Geology of the Salton Trough '' ( PDF ) . Biology Department . Western Washington University . Retrieved 2010 - 06 - 06 . Jump up ^ Singer E. `` Ancient Lake
Cahuilla -- Geology of the Imperial Valley '' . Archived from the original on June 1 , 2009 . Retrieved 2009 - 07 - 10 . ^ Jump up to : Pat Laflin ( 29 July
2003 ) . `` The Salton Sea : California 's Overlooked Treasure '' ( PDF ) . Coachella Valley Historical Society . pp. 21 -- 26 . Retrieved 11 February 2015 .
Jump up ^ `` Carpelan , Lars H. History of the Salton Sea '' ( PDF ) . Jump up ^ The Salton Sea -- Its Beginnings . Accessed 2010 - 06 - 14 Jump up ^ `` The
Salton Sea : California 's Overlooked Treasure , Chapter 4 '' .
</item 3>

<item 4>
Salton Sea
depth 43 ft ( 13 m ) Water volume 6,000,000 acre ⋅ ft ( 7.4 km ) Surface elevation − 236 ft ( − 71.9 m ) ( below sea level ) Settlements Bombay Beach , Desert
Beach , Desert Shores , Salton City , Salton Sea Beach , North Shore References U.S. Geological Survey Geographic Names Information System : Salton Sea Map of
the Salton Sea drainage area The Salton Sea is a shallow , saline , endorheic rift lake located directly on the San Andreas Fault , predominantly in California
's Imperial and Coachella valleys . The lake occupies the lowest elevations of the Salton Sink in the Colorado Desert of Imperial and Riverside Counties in
Southern California . Its surface is 236.0 ft ( 71.9 m ) below sea level as of January 2018 . The deepest point of the sea is 5 ft ( 1.5 m ) higher than the
lowest point of Death Valley . The sea is fed by the New , Whitewater , and Alamo rivers , as well as agricultural runoff , drainage systems , and creeks .
</item 4>

<item 5>
Salton Sea
Surface water temperature ( Sandy Beach ) Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec 57 ° F 14 ° C 57 ° F 14 ° C 64 ° F 18 ° C 72 ° F 22 ° C 77 ° F 25 ° C
82 ° F 28 ° C 90 ° F 32 ° C 91 ° F 33 ° C 86 ° F 30 ° C 81 ° F 27 ° C 72 ° F 22 ° C 61 ° F 17 ° C In popular culture ( edit ) An abandoned boat stuck in the
ground , close to the west coast marina of the Salton Sea Films The documentary Plagues & Pleasures on the Salton Sea ( which premiered at the 2004 Slamdance
Film Festival and , with the addition of John Waters as narrator , premiered at the Provincetown International Film Festival in Massachusetts and opened in
select theaters on February 24 , 2006 ) , covers the first 100 years of the Salton Sea , along with the environmental issues and offbeat residents of the region
.
</item 5>

<item 6>
Salton Sea
Originally , it was feared that the waterfall would recede upstream to the true main path of the Colorado , becoming up to 100 to 300 feet ( 30 to 91 m ) high ,
at which point it would be practically impossible to fix the problem . Salton Sea As the basin filled , the town of Salton , a Southern Pacific Railroad siding
, and Torres - Martinez Native American land were submerged . The sudden influx of water and the lack of any drainage from the basin resulted in the formation
of the Salton Sea . The U.S. Navy conducted a preliminary inspection of the Salton Sea in January 1940 , and the Salton Sea Test Base ( SSTB , run by Sandia
Labs ) was initially commissioned as the Naval Auxiliary Air Station , Salton Sea , in October 1942 . The SSTB , just to the south - east of Salton City ,
originally functioned as an operational and training base for seaplanes .
</item 6>

<item 7>
Salton Sea
The California Department of Water Resources and California Department of Fish and Game are leading the effort to develop a preferred alternative for the
restoration of the Salton Sea ecosystem and the protection of wildlife dependent on that ecosystem . On January 24 , 2008 , the California Legislative Analyst
's Office released a report titled `` Restoring the Salton Sea . '' The preferred alternative outlined in the draft plan calls for spending almost $9 billion
over 25 years and proposes a smaller but more manageable Salton Sea . The amount of water available for use by humans and wildlife would be reduced by 60 % from
365 mi ( 945 km ) to about 147 mi ( 381 km ) . About 52 mi ( 84 km ) of barrier and perimeter dikes -- constructed most likely out of boulders , gravel , and
stone columns -- would be erected , along with earthen berms to corral the water into a horseshoe shape along the northern shoreline of the sea from San Felipe
Creek on the west shore to Bombay Beach on the east shore .
</item 7>

<item 8>
Salton Sea
Salton Sea - wikipedia Salton Sea Jump to : navigation , search For other uses , see Salton Sea ( disambiguation ) . Salton Sea Location Colorado Desert
Imperial and Riverside Counties , California , U.S. Coordinates 33 ° 18 ′ N 115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Coordinates : 33 ° 18 ′ N
115 ° 48 ′ W ﻿ / ﻿ 33.3 ° N 115.8 ° W ﻿ / 33.3 ; - 115.8 Type Endorheic rift lake Primary inflows Alamo River New River Whitewater River Primary outflows None
Catchment area 8,360 square miles ( 21,700 km ) Basin countries United States , Mexico Surface area 343 sq mi ( 889 km ) Max .
</item 8>

<item 9>
Salton Sea
Many of the species of fish that lived in the sea have been killed off by the combination of pollutants , salt levels , and algal blooms . Dead fish have been
known to wash up in mass quantities on the beaches . The smell of the lake , combined with the stench of the decaying fish , also contributed to the decline of
the tourist industry around the Salton Sea . Many people now visit the Salton Sea and the surrounding settlements to explore the abandoned structures . The town
of Niland is 1.5 miles ( 3 km ) southeast of the sea , with a population of 1,006 . Evidence of geothermal activity is also visible . Mudpots and mud volcanoes
are found on the eastern side of the Salton Sea . A number of geothermal electricity generation plants are located along the southeastern shore of the Salton
Sea in Imperial County . The US Geological Survey describes the smell as `` objectionable '' , `` noxious '' , `` unique '' , and `` pervasive '' .
</item 9>

<item 10>
Salton Sea
The resulting outflow overwhelmed the engineered canal , and the river flowed into the Salton Basin for two years , filling the historic dry lake bed and
creating the modern sea , before repairs were completed . While it varies in dimensions and area with fluctuations in agricultural runoff and rainfall , the
Salton Sea is about 15 miles ( 24 km ) by 35 miles ( 56 km ) . With an estimated surface area of 343 square miles ( 890 km ) or 350 square miles ( 910 km ) ,
the Salton Sea is the largest lake in California . The average annual inflow is less than 1,200,000 acre feet ( 1.5 km ) , which is enough to maintain a maximum
depth of 43 feet ( 13 m ) and a total volume of about 6,000,000 acre feet ( 7.4 km ) . However , due to changes in water apportionments agreed upon for the
Colorado River under the Quantification Settlement Agreement of 2003 , the overall water level of the sea is expected to decrease significantly between 2013 and
2021 .
</item 10>

<item 11>
Salton Sea
San Diego County Water Authority . Retrieved 2014 - 10 - 14 . Jump up ^ See http://www.usbr.gov/lc/region/programs/SaltonSea_2004-2014.xlsx , linked at
https://www2.usgs.gov/saltonsea/monitoring.html Jump up ^ Khaled M. Bali ( 5 October 2013 ) . `` Salton Sea and Salinity '' . UC Davis , Cooperative Extension
Imperial County . Retrieved 2015 - 06 - 29 . The salinity of the Pacific Ocean is approximately 35,000 mg / l ( 1 ppm = 1 mg / l ) . Colorado River water
salinity is about 650 -- 700 mg / L. Salton Sea salinity is about 44,000 mg / L , that is approximately 4.4 % salt . The amount of salts that is deposited in
the Imperial Valley agricultural land with irrigation water is approximately four million tons of salts annually . Jump up ^ Alles , DL ( 2007 - 08 - 06 ) . ``
Geology of the Salton Trough '' ( PDF ) .
</item 11>

<item 12>
Salton Sea
Additional activities at the base have included experimental testing of solidfuel plane - launched rockets , jet - assist take - off testing , aeroballistic
testing of inert atomic weapon test units at land and marine target areas , training bombing at marine targets , testing of the effects of long - term storage
on atomic weapons , testing of the parachute landing systems of the Project Mercury space capsules , parachute training and testing , and military training
exercises . The base was abandoned in 1978 . The continuing intermittent flooding of the Imperial Valley from the Colorado River led to the idea of the need for
a dam on the Colorado River for flood control . Subsequent evolution ( edit ) A gaseous mud volcano The Salton Sea had some success as a resort area , with
Salton City , Salton Sea Beach , and Desert Shores , on the western shore and Desert Beach , North Shore , and Bombay Beach , built on the eastern shore in the
1950s . However , many of the settlements substantially shrank in size , or have been abandoned , mostly due to the increasing salinity and pollution of the
lake over the years from agricultural runoff and other sources .
</item 12>

<item 13>
Salton Sea
Geological Survey . Sperry RL ( Winter 1975 ) . `` When the Imperial Valley Fought for its Life '' . Journal of San Diego History . 21 ( 1 ) . GoogleBooks.com :
The Salton Sea : An account of Harriman 's fight with the Colorado River deBuys , William and Myers , Joan ( 1999 ) , `` Salt Dreams : Land and Water in Low -
down California '' , University of New Mexico Press , Albuquerque , ISBN 0 - 8263 - 2126 - 7 Metzler , Chris and Springer , Jeff ( 2006 ) . Plagues & Pleasures
on the Salton Sea , Tilapia Film -- history of the Salton Sea , and interviews with residents and naturalists . Stevens , Joseph E. Hoover Dam . University of
Oklahoma Press , 1988 . details on the Salton Sea disaster Stringfellow , Kim Greetings from the Salton Sea : Folly and Intervention in the Southern California
Landscape , 1905 -- 2005 . Columbia College Chicago Press , 2005 .
</item 13>

<item 14>
Salton Sea
The central portion of the sea would be allowed to evaporate almost completely and would serve as a brine sink , while the southern portion of the sea would be
constructed into a saline habitat complex . Construction on the project would be completed by 2035 . Salt deposits along the eastern shore of the sea The sale
of the Imperial water to San Diego County resulted in a reduction in agricultural runoff needed to replenish the sea . During the first 15 years , the
irrigation district has been required to put water into the Salton Sea to compensate for the loss of runoff . Since the requirement expires in 2017 , the
district sent a letter to the California State Water Resources Control Board in 2014 asking that the board sponsor negotiations to get the state to fulfill its
obligation to stop the deterioration of the sea . Pacific Institute , an Oakland - based environmental think tank , was warning that the lack of replenishment
water was leading to a `` period of very rapid deterioration . '' The rapidly shrinking sea was a `` looming environmental and public health crisis '' With the
increased shrinkage , dust storms would increase and a rotten - egg smell could reach to the coastal cities .
</item 14>

<item 15>
Salton Sea
Columbia College Chicago Press , 2005 . ISBN 978 - 1 - 935195 - 32 - 0 External links ( edit ) Wikimedia Commons has media related to Salton Sea . Wikivoyage
has a travel guide for Salton Sea . Official Salton Sea Authority website U.S. Bureau of Reclamation : Salton Sea Restoration Project Office Salton Sea Action
Committee Salton Basin overview Salton Sea Ecosystem Monitoring and Assessment Plan United States Geological Survey `` The Salton Sea '' -- Photo Essay by Scott
London National Geographic photos of the Salton Sea Youtube.com : `` The Accidental Sea '' Saltonseadocumentary.com : Plagues & Pleasures on the Salton Sea --
documentary film . Earth 's oceans and seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara
Sea Laptev Sea Lincoln Sea Prince Gustav Adolf Sea Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea
Archipelago Sea Argentine Sea Baffin Bay Balearic Sea Baltic Sea Bay of Biscay Bay of Bothnia Bay
</item 15>

<item 16>
Salton Sea
Fertilizer runoffs have resulted in eutrophication , with large algal blooms and elevated bacterial levels . By 2014 , large swaths of lake bed were exposed and
salt levels drastically increased due to mandated water transfers to metropolitan areas along the coast and other factors , limiting the water inflow . Besides
the resulting fish kills , the shrinking lake interrupts the bird migration , causes dust clouds , and impacts local tourism negatively . Remediation efforts (
edit ) Past efforts and proposals for a Sea level canal ( edit ) Map of New River and Alamo River courses Alternatives for `` saving '' the Salton Sea have been
evaluated since 1955 . The New River passes from Mexicali , Baja California , to the Imperial Valley , and on to the Salton Sea . Much of the current interest
in the sea was sparked in the 1990s by Congressman Sonny Bono . His widow , Mary Bono Mack , elected to fill his seat , has continued to be interested in the
Salton Sea , as has Representative Jerry Lewis of Redlands . In 1998 , the Sonny Bono Salton Sea Restoration Project was named for the politician .
</item 16>

<item 17>
Salton Sea
Ecology ( edit ) See also : Sonny Bono Salton Sea National Wildlife Refuge § Wildlife Fish population ( edit ) Due to the high salinity , very few fish species
can tolerate living in the Salton Sea . Introduced tilapia are the main fish that can tolerate the high salinity levels and pollution . Other freshwater fish
species live in the rivers and canals that feed the Salton Sea , including threadfin shad , carp , red shiner , channel catfish , white catfish , largemouth
bass , mosquitofish , sailfin molly , and the vulnerable desert pupfish . Avian population ( edit ) The Salton Sea has been termed a `` crown jewel of avian
biodiversity '' by Dr. Milt Friend of the Salton Sea Science Office . Over 400 species have been documented at the Salton Sea . The most diverse and probably
the most significant populations of bird life in the continental United States are hosted , rivaled only by Big Bend National Park in Texas . It supports 30 %
of the remaining population of the American white pelican . The Salton Sea is also a major resting stop on the Pacific Flyway .
</item 17>

<item 18>
Salton Sea
. Bulletin of the Seismological Society of America . 98 ( 4 ) : 1720 -- 29 . Bibcode : 2008BuSSA ... 98.1720 L . doi : 10.1785 / 0120070252 . Jump up ^
https://www2.usgs.gov/saltonsea/saltonWorkshops/eutrofin.pdf Jump up ^ U.S. Fish & Wildlife Service ( 2008 ) . `` Sonny Bono Salton Sea National Wildlife Refuge
: Wildlife List '' ( PDF ) . Jump up ^ Morrison , Patt ( September 17 , 2014 ) `` A persuasive case for saving the Salton Sea , California 's biggest lake ''
Los Angeles Times Interview with Tim Krantz Jump up ^ `` ca.audubon.org '' ( PDF ) . Jump up ^ `` Ross 's Gull -- 2006 '' . www.southwestbirders.com . Retrieved
2017 - 12 - 12 . Jump up ^ Dudek and ICF International ( 2012 ) . Desert Renewable Energy Conservation Plan ( DRECP ) Baseline Biology Report .
</item 18>

<item 19>
Salton Sea
A lake exists only during times it is replenished by the rivers and rainfall , a cycle that has repeated itself many times over hundreds of thousands of years ,
perhaps cycling every 400 to 500 years . Evidence that the basin was occupied periodically by multiple lakes includes wave - cut shorelines at various
elevations preserved on the hillsides of the east and west margins of the present lake , the Salton Sea . These indicate that the basin was occupied
intermittently as recently as a few hundred years ago . The last of the Pleistocene lakes to occupy the basin was Lake Cahuilla , also periodically identified
on older maps as Lake LeConte or the Blake Sea , after American professor and geologist William Phipps Blake . Throughout the Spanish period of California 's
history , the area was referred to as the `` Colorado Desert '' after the Colorado River . In a railroad survey completed in 1855 , it was called `` the Valley
of the Ancient Lake '' . On several old maps from the Library of Congress , it has been found labeled `` Cahuilla Valley '' ( after the local Native American
tribe ) and `` Cabazon Valley '' ( after a local Native American chief -- Chief Cabazon ) .
</item 19>

<item 20>
Salton Sea
The Salton Sea is also a major resting stop on the Pacific Flyway . On 18 November 2006 , a Ross 's gull , a high Arctic bird , was sighted and photographed
there . Increasing salinity ( edit ) Dead fish on the western shore of Salton City The lack of an outflow means the Salton Sea does not have a natural
stabilization system ; it is very dynamic . Fluctuations in the water level caused by variations in agricultural runoff , the ancient salt deposits in the lake
bed , and the relatively high salinity of the inflow feeding the sea are all causing ever - increasing salinity . The body was initially a freshwater lake , but
by the 1960s its rising salinity had begun to jeopardize some of the species in it . With a salinity now exceeding 5.0 % w / v ( saltier than seawater ) , most
species of fish can no longer survive there . A freshwater fish notable for its ability to withstand the rising salinity of the Salton Sea , the desert pupfish
, can survive salinities ranging from 0.0 % to 7.0 % .
</item 20>
=== END ITEM id=6ecaa5e3d0c1ba78 ===

=== ITEM id=07446dff81b1ccab ===
Gold sentences and facts:
Sentence 0: The theory is generally associated with Hirschman . He presented a complete theoretical formulation of the strategy . Underdeveloped countries display common characteristics : low levels of GNI per capita and slow GNI per capita growth , large income inequalities and widespread poverty , low levels of productivity , great dependence on agriculture , a backward industrial structure , a high proportion of consumption and low savings , high rates of population growth and dependency burdens , high unemployment and underemployment , technological backwardness and dualism ( existence of both traditional and modern sectors ) . In a less - developed country , these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources . With a lack of investors and entrepreneurs , cash flows can not be directed into various sectors that influence balanced economic growth .
  Fact 0.0: The theory is generally associated with Hirschman.
  Fact 0.1: Hirschman presented a complete theoretical formulation of the strategy.
  Fact 0.2: Underdeveloped countries display common characteristics.
  Fact 0.3: Underdeveloped countries have low levels of GNI per capita.
  Fact 0.4: Underdeveloped countries have slow GNI per capita growth.
  Fact 0.5: Underdeveloped countries have large income inequalities.
  Fact 0.6: Underdeveloped countries have widespread poverty.
  Fact 0.7: Underdeveloped countries have low levels of productivity.
  Fact 0.8: Underdeveloped countries have great dependence on agriculture.
  Fact 0.9: Underdeveloped countries have a backward industrial structure.
  Fact 0.10: Underdeveloped countries have a high proportion of consumption and low savings.
  Fact 0.11: Underdeveloped countries have high rates of population growth and dependency burdens.
  Fact 0.12: Underdeveloped countries have high unemployment and underemployment.
  Fact 0.13: Underdeveloped countries have technological backwardness.
  Fact 0.14: Underdeveloped countries have dualism, meaning both traditional and modern sectors exist.
  Fact 0.15: In a less-developed country, these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources.
  Fact 0.16: In a less-developed country, a lack of investors and entrepreneurs means cash flows cannot be directed into various sectors that influence balanced economic growth.

Retrieved items:
<item 1>
Strategy of unbalanced growth
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Strategy of unbalanced growth
11 , No. 2 ( Jun. , 1959 ) , pp. 167 -- 190 Notes ( edit ) References ( edit ) Hirschman , Albert O . `` The Strategy of Economic Development , '' in Agarwal ,
A.N. and Singh , S.P. ( eds ) , Accelerating Investment in Developing Economies ( London Oxford Press , 1969 ) Thirwall , A.P. Growth and Development : With
special reference to developing economies ( London : Macmillian Press ltd ... , sixth edition . 1999 ) , pp237 -- 242 . Scitovsky , Tibor . Papers on welfare
and Growth ( London George Allen and Unwin ltd ... 1965 ) Refer to 5th paper entitled `` Growth -- Balanced and Unbalanced '' . Nath , S.K. , `` Balanced Growth
. '' in Livingstone ( ed ) , Economic Policy for Development ( Harmodworth , Middlesex : Penguin Books ltd. 1971 ) Han Singer , `` The Concept of Balanced
Growth and Economic Development ; Theory and Facts , '' University of Texas Conference on Economic Development , April 1958 .
</item 2>

<item 3>
Strategy of unbalanced growth
Therefore , growth need not take place in a balanced way . Supporters of the unbalanced growth doctrine include Albert O. Hirschman , Hans Singer , Paul
Streeten , Marcus Fleming , Prof. Rostov and J. Sheehan . Contents ( hide ) 1 Introduction 2 Complementarity 3 Induced investment 4 External economies 5 Social
Overhead Capital 6 Development via capital imbalances 7 Backward and forward linkages 8 Linkages and last industries 8.1 Disadvantages 9 Further reading 10
Notes 11 References Introduction ( edit ) The theory is generally associated with Hirschman . He presented a complete theoretical formulation of the strategy .
Underdeveloped countries display common characteristics : low levels of GNI per capita and slow GNI per capita growth , large income inequalities and widespread
poverty , low levels of productivity , great dependence on agriculture , a backward industrial structure , a high proportion of consumption and low savings ,
high rates of population growth and dependency burdens , high unemployment and underemployment , technological backwardness and dualism ( existence of both
traditional and modern sectors ) .
</item 3>

<item 4>
Strategy of unbalanced growth
( hide ) Development Economics : Partial Theories of Development Dual - sector model Big push model Critical minimum effort theory Ragnar Nurkse 's balanced
growth theory Strategy of unbalanced growth Social dualism Technological dualism Fei -- Ranis model of economic growth Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Strategy_of_unbalanced_growth&oldid=838124154 '' Categories : Economic growth Hidden categories : Wikipedia articles
that are incomprehensible from August 2016 All Wikipedia articles that are incomprehensible Articles lacking in - text citations from January 2012 All articles
lacking in - text citations All articles with unsourced statements Articles with unsourced statements from February 2013 Wikipedia articles needing
clarification from February 2013 Articles with unsourced statements from March 2012 All articles with specifically marked weasel - worded phrases Articles with
specifically marked weasel - worded phrases from February 2013 Talk Contents About Wikipedia Deutsch Français 中文 Edit links This page was last edited on 25
April 2018 , at 02 : 21 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 4>

<item 5>
Strategy of unbalanced growth
The services provided should be subject to public control . The services can not be imported . The investment needed to provide services should be characterized
by some unevenness as well as by high capital output ratio . Development via capital imbalances ( edit ) The strategy of unbalanced growth has been discussed
within the frameworks of development through shortage of SOC and development through excess of SOC . In the first case , the country invests in direct
productive activities ( DPA ) . Direct productive activity increases demand for SOC , inducing investment . In the second case , SOC expands , which reduces the
cost of services , inducing investment in DPA . The cost of producing any unit of output of DPA is inversely proportional to SOC . The economy 's major
objective is to attain increasing output of DPA . One of the paradoxes of development is that poor countries can not afford to be economical . According to
Hirschman , resources are not scarce per se , but the ability to employ those resources may be lacking . To explain unbalanced growth , Hirschman assumes that
the country invests in either DPA or SOC .
</item 5>

<item 6>
Strategy of unbalanced growth
Both paths set up incentives and an evaluation of their respective efficiency depends on the strengths of entrepreneurial motivations and the response to public
pressure of the authorities responsible for SOC . The major characteristic of the two paths of development is that they yield excess dividends . SOC built ahead
of demand creates this demand by making a country more attractive to DPA investors . DPA that outpaces SOC development , creates demand to expand SOC . Balanced
growth of DPA and SOC is not achievable in underdeveloped countries , nor it is not a desirable policy , as it does not set up the incentives and the pressure
that make for this dividend of induced investment decisions . Backward and forward linkages ( edit ) Hirschman introduces the concept of backward and forward
linkages . A forward linkage is created when investment in a particular project encourages investment in subsequent stages of production . A backward linkage is
created when a project encourages investment in facilities that enable the project to succeed . Normally , projects create both forward and backward linkages .
Investment should be made in those projects that have the greatest total number of linkages .
</item 6>

<item 7>
Strategy of unbalanced growth
Convergence occurs as the output of external economies diminishes at each step . Growth sequences tend to move towards convergence or divergence and the policy
is usually concerned with preventing rapid convergence and promoting the possibility of divergence . External economies ( edit ) New projects often appropriate
external economies created by preceding ventures and create external economies that may be utilized by subsequent ones . Sometimes the project undertaken
creates external economies , causing private profit to fall short of what is socially desirable . The reverse is also possible . Some ventures have a larger
input of external economies than the output . Therefore , Hirschman says , `` the projects that fall into this category must be net beneficiaries of external
economies '' . Social Overhead capital ( edit ) Social Overhead Capital ( SOC ) is defined as basic services without which primary , secondary and tertiary
productive activities can not function . In a narrow sense , Social Overhead Capital is defined to include transportation and electricity , while in a wider
sense , it includes all public services , including law and order and education . Criteria for classifying an asset as Social Overhead Capital include : The
services provided by the activity should facilitate a great variety of economic activities . The services provided should be subject to public control .
</item 7>

<item 8>
Economy of India
Jump up ^ Datt & Sundharam 2009 , pp. 185 -- 187 Jump up ^ Cameron , John ; Ndhlovu , P Tidings ( September 2001 ) . `` Cultural Influences on Economic Thought
in India : Resistance to diffusion of neo-classical economics and the principles of Hinduism '' ( PDF ) . Economic Issues . 6 ( 2 ) . Archived from the original
( PDF ) on 23 August 2006 . Retrieved 17 January 2011 . Jump up ^ Roy , Subroto ( 22 September 1998 ) . `` Milton Friedman on the Nehru / Mahalanobis Plan '' .
India Policy Institute . Retrieved 16 July 2005 . Jump up ^ Panagariya 2008 , pp. 6 -- 7 Jump up ^ Tripathi , Salil ( 13 June 2006 ) . `` Escaping the ' Hindu
rate of growth ' '' . The Guardian . London . Retrieved 25 November 2010 . Jump up ^ Datt & Sundharam 2009 , pp.
</item 8>

<item 9>
Economy of India
45 -- 46 Jump up ^ Panagariya 2008 , pp. 164 -- 165 Jump up ^ Sachs , D. Jeffrey ; Bajpai , Nirupam ; Ramiah , Ananthi ( 2002 ) . `` Understanding Regional
Economic Growth in India '' ( PDF ) . Working paper 88 . Harvard University . Archived from the original ( PDF ) on 1 July 2007 . Jump up ^ Kurian , N.J. ``
Regional disparities in india '' . Planning Commission of India . Retrieved 6 August 2005 . ^ Jump up to : Datt & Ravallion ( 2011 ) , Has India 's economic
growth become more pro-poor in the wake of economic reforms ? , The World Bank Economic Review , 25 ( 2 ) , pp 157 - 189 Jump up ^ Tripathi , Sabyasachi (
December 2013 ) , Has urban economic growth in Post-Reform India been pro-poor between 1993 - 94 and 2009 - 10 ? Indian Council for Research on International
Economic Relations , MPRA Paper No.
</item 9>

<item 10>
Strategy of unbalanced growth
Strategy of unbalanced growth - Wikipedia Strategy of unbalanced growth Jump to : navigation , search This article may be incomprehensible or very hard to
understand . In particular , it uses both very general statements which are not further clarified or contextualized , and technical jargon that is not explained
. Please help by rewording it if the intended meaning can be determined . The talk page may have details . ( August 2016 ) ( Learn how and when to remove this
template message ) This article includes a list of references , related reading or external links , but its sources remain unclear because it lacks inline
citations . Please help to improve this article by introducing more precise citations . ( January 2012 ) ( Learn how and when to remove this template message )
Unbalanced growth is a natural path of economic development . Situations that countries are in at any one point in time reflect their previous investment
decisions and development . Accordingly , at any point in time desirable investment programs that are not balanced investment packages may still advance welfare
. Unbalanced investment can complement or correct existing imbalances . Once such an investment is made , a new imbalance is likely to appear , requiring
further compensating investments .
</item 10>

<item 11>
Strategy of unbalanced growth
These investments create a new imbalance , requiring another balancing investment . One sector will always grow faster than another , so the need for unbalanced
growth will continue as investments must complement existing imbalance . Hirschman states `` If the economy is to be kept moving ahead , the task of development
policy is to maintain tensions , disproportions and disequilibrium '' . This situation exists for all societies , developed or underdeveloped . Complementarity
( edit ) Complementarity is a situation where increased production of one good or service builds up demand for the second good or service . When the second
product is privately produced , this demand will lead to imports or higher domestic production of the second product , as it will be in the interests of the
producers to do so . Otherwise , the increased demand takes the form of political pressure . This is the case for such public services such as law and order ,
education , water and electricity that can not reasonably be imported . Induced investment ( edit ) Complementarity allows investment in one industry or sector
to encourage investment in others . This concept of induced investment is like a multiplier , because each investment triggers a series of subsequent events .
</item 11>

<item 12>
Graph query row:
person: Albert O. Hirschman
relationship: CREATED
work: The Strategy of Economic Development
</item 12>

<item 13>
Economy of India
179 Jump up ^ Kumar 2005 , p. 519 Jump up ^ Irfan Habib , Dharma Kumar , Tapan Raychaudhuri ( 1987 ) . The Cambridge Economic History of India ( PDF ) . 1 .
Cambridge University Press . p. 165 . CS1 maint : Multiple names : authors list ( link ) Jump up ^ Kumar 2005 , pp. 520 -- 521 Jump up ^ Roy 2006 , pp. 22 -- 24
Jump up ^ Parthasarathi , Prasannan ( 2011 ) , Why Europe Grew Rich and Asia Did Not : Global Economic Divergence , 1600 -- 1850 , Cambridge University Press ,
p. 45 , ISBN 978 - 1 - 139 - 49889 - 0 Jump up ^ Angus Maddison ( 2007 ) . The World Economy Volume 1 : A Millennial Perspective Volume 2 : Historical
Statistics . Academic Foundation . p. 260 . Jump up ^ Maddison , Angus ( 2007 ) , Contours of the World Economy , 1 -- 2030 AD .
</item 13>

<item 14>
Economy of India
83 -- 85 . Jump up ^ Paul Bairoch ( 1995 ) . Economics and World History : Myths and Paradoxes . University of Chicago Press . pp. 95 -- 104 . Jump up ^ Chris
Jochnick , Fraser A. Preston ( 2006 ) , Sovereign Debt at the Crossroads : Challenges and Proposals for Resolving the Third World Debt Crisis , pages 86 - 87 ,
Oxford University Press ^ Jump up to : Parthasarathi , Prasannan ( 2011 ) , Why Europe Grew Rich and Asia Did Not : Global Economic Divergence , 1600 -- 1850 ,
Cambridge University Press , pp. 38 -- 45 , ISBN 978 - 1 - 139 - 49889 - 0 Jump up ^ Kumar 2005 , p. 422 Jump up ^ Maddison , Angus ( 2003 ) : Development
Centre Studies The World Economy Historical Statistics : Historical Statistics , OECD Publishing , ISBN 9264104143 , page 261 Jump up ^ James Cypher ( 2014 ) .
The Process of Economic Development . Routledge .
</item 14>

<item 15>
History of capitalism
After the abandonment of the Bretton Woods system in 1971 , and the strict state control of foreign exchange rates , the total value of transactions in foreign
exchange was estimated to be at least twenty times greater than that of all foreign movements of goods and services ( EB ) . The internationalization of finance
, which some see as beyond the reach of state control , combined with the growing ease with which large corporations have been able to relocate their operations
to low - wage states , has posed the question of the ' eclipse ' of state sovereignty , arising from the growing ' globalization ' of capital . While economists
generally agree about the size of global income inequality , there is a general disagreement about the recent direction of change of it . In cases such as China
, where income inequality is clearly growing it is also evident that overall economic growth has rapidly increased with capitalist reforms . The book The
Improving State of the World , published by the libertarian think tank Cato Institute , argues that economic growth since the Industrial Revolution has been
very strong and that factors such as adequate nutrition , life expectancy , infant mortality , literacy , prevalence of child labor , education , and available
free time have improved greatly .
</item 15>

<item 16>
Economy of India
Essays in Macro-Economic History , Oxford University Press , ISBN 978 - 0 - 19 - 922721 - 1 , p. 382 , table A. 7 Jump up ^ Panagariya 2008 , pp. 31 -- 32 Jump
up ^ Panagariya 2008 , p. 24 Jump up ^ Staley , Sam ( 2006 ) . `` The Rise and Fall of Indian Socialism : Why India embraced economic reform '' . Reason .
Retrieved 17 January 2011 . Jump up ^ Data Source : Tables of Prof. Angus Maddison ( 2010 ) . The per capita GDP over various years and population data can be
downloaded in a spreadsheet from here . Jump up ^ The 2015 estimate is retrieved from the International Monetary Fund . ^ Jump up to : Das , Gurcharan ( 2002 )
. India Unbound . Anchor Books . pp. 167 -- 174 . ISBN 978 - 0 - 385 - 72074 - 8 . Jump up ^ Datt & Sundharam 2009 , pp.
</item 16>

<item 17>
History of capitalism
Similar increases were seen in all industrialized capitalist economies , some of which , such as France , have reached even higher ratios of government
expenditures to GNP than the United States . A broad array of new analytical tools in the social sciences were developed to explain the social and economic
trends of the period , including the concepts of post-industrial society and the welfare state . The long postwar boom ended in the 1970s , amid the economic
crises experienced following the 1973 oil crisis . The `` stagflation '' of the 1970s led many economic commentators and politicians to embrace market -
oriented policy prescriptions inspired by the laissez - faire capitalism and classical liberalism of the 19th century , particularly under the influence of
Friedrich Hayek and Milton Friedman . The theoretical alternative to Keynesianism was more compatible with laissez - faire and emphasized rapid expansion of the
economy . Market - oriented solutions gained increasing support in the capitalist world , especially under leadership of Ronald Reagan in the U.S. and Margaret
Thatcher in the UK in the 1980s .
</item 17>

<item 18>
Economy of India
The Hindu . Chennai. 2 October 2005 . Retrieved 6 December 2010 . Jump up ^ Data table in Maddison A ( 2007 ) , Contours of the World Economy I - 2030AD ,
Oxford University Press , ISBN 978 - 0199227204 Jump up ^ Roy 2006 , pp. 158 -- 160 Jump up ^ Kumar 2005 , pp. 538 -- 540 Jump up ^ Kumar 2005 , pp. 826 -- 827
Jump up ^ Kumar 2005 , pp. 876 -- 877 Jump up ^ Maddison A ( 2007 ) , Contours of the World Economy I - 2030AD , Oxford University Press , ISBN 978 - 0199227204
. The data tables from this book are available online here ( 2 ) Jump up ^ Andre Gunder Frank , Robert A. Denemark ( 2015 ) . Reorienting the 19th Century :
Global Economy in the Continuing Asian Age . Routledge . pp. 83 -- 85 . Jump up ^ Paul Bairoch ( 1995 ) .
</item 18>

<item 19>
Strategy of unbalanced growth
In a less - developed country , these characteristics lead to scarce resources or inadequate infrastructure to exploit these resources . With a lack of
investors and entrepreneurs , cash flows can not be directed into various sectors that influence balanced economic growth . Hirschman contends that deliberate
unbalancing of the economy according to the strategy is the best method of development and if the economy is to be kept moving ahead , the task of development
policy is to maintain tension , disproportions and disequilibrium . Balanced growth should not be the goal but rather the maintenance of existing imbalances ,
which can be seen from profit and losses . Therefore , the sequence that leads away from equilibrium is precisely an ideal pattern for development . Unequal
development of various sectors often generates conditions for rapid development . More - developed industries provide undeveloped industries an incentive to
grow . Hence , development of underdeveloped countries should be based on this strategy . The path of unbalanced growth is described by three phases :
Complementary Induced investment External economies Singer believed that desirable investment programs always exist within a country that represent unbalanced
investment to complement the existing imbalance . These investments create a new imbalance , requiring another balancing investment .
</item 19>

<item 20>
Strategy of unbalanced growth
Paul Streeten , `` Unbalanced Growth . '' Economic Integration , Sythoff , Leiden ( Netherlands ) , 1961 . Reprinted in A.N. Agarwala and S.P. Singh , ( eds . )
, Accelerating Investment in Developing Economies ( London : Oxford University Press , 1969 ) .
</item 20>
=== END ITEM id=07446dff81b1ccab ===

=== ITEM id=c676121a85f9a41e ===
Gold sentences and facts:
Sentence 0: Year City State , province , dept. , etc . Country Notes 7500 BC Tlapacoya Ixtapaluca Mexico 4000 BC Puerto Hormiga Culture Cartagena Colombia 3710 BC Aspero Norte Chico Peru 2627 BC Caral Norte Chico Peru 1500 BC Kaminaljuyu Guatemala city Guatemala 800 BC Cuicuilco Mexico City Mexico 700 BC Ticul Yucatán Mexico 500 BC Cholula Puebla Mexico 300 BC Teotihuacan México Mexico In the Valley of Mexico 200 Mitla Oaxaca Mexico 200 Acanceh Yucatan Mexico 500 Cuenca Azuay Ecuador 524 Ejutla Oaxaca Mexico ( 1 ) 550 Izamal Yucatan Mexico 600 Cahokia Illinois United States 713 Tula Hidalgo Mexico 1001 L'Anse aux Meadows Newfoundland and Labrador Canada Oldest known European ( Norse ) settlement in the Americas . Possibly founded by Leif Erikson , as part of Vinland , in 1001 AD . 1000 Acoma Pueblo and Taos Pueblo New Mexico United States 1050 Motul Yucatán Mexico 1050 Pachuca Hidalgo Mexico 1100 Cusco Cusco Province Peru 1100 Oraibi Arizona United States ( Hopi Reservation ) ( 2 ) 1168 Ecatepec Estado de Mexico Mexico 1259 Chimaulhuacan Mexico State Mexico 1313 Xalapa Veracruz Mexico 1325 Tenochtitlan Mexico City Mexico Largest pre-Columbian city in the Americas , later called Mexico City . 1450 Zuni Pueblo New Mexico United States ( 3 ) 1470 Iximche Chimaltenango Guatemala 1492 La Navidad Nord - Est Haiti First European settlement in the New World during the Age of Discovery . 1493 La Isabela Puerto Plata Dominican Republic 1498 Santo Domingo Distrito Nacional Dominican Republic Capital of the Dominican Republic . Oldest continuously inhabited European established settlement in the Americas . Founded in 1498 , by Bartholomew Columbus . 1502 Santa Cruz del Seibo El Seibo Dominican Republic 1504 Azua de Compostela Azua Dominican Republic 1504 Santiago de los Caballeros Santiago Dominican Republic 1505 Cotuí Sánchez Ramírez Dominican Republic 1506 Salvaleón de Higüey La Altagracia Dominican Republic 1508 Bonao Monseñor Nouel Dominican Republic 1508 Caparra Puerto Rico United States First city founded by Europeans , although not continuously inhabited , in the United States . Abandoned in 1521 with the removal of the capital to San Juan . 1510 Santa Maria la Antigua del Darien Urabá Colombia First city founded by Europeans on the continent of South America . 1510 Nombre de Dios Colon Panama Oldest continuously inhabited European established settlement in Panama . 1511 Baracoa Guantánamo Cuba Oldest continuously inhabited European established settlement in Cuba , former capital of Cuba . 1513 Bayamo Granma Cuba 1514 Sancti Spiritus Santi Spiritus Cuba 1514 Trinidad Santi Spiritus Cuba 1515 Santiago Santiago After Baracoa and before Havana , Santiago was the second capital of Cuba . Cuba 1519 Havana Havana Cuba 1519 La Villa Rica de la Vera Cruz , ( Veracruz ) Veracruz Mexico Oldest continuously inhabited European established settlement in Mexico . 1519 Panama City Panamá Panama First European established city on the Pacific Coast of the Americas . Founded in 1519 , at the present day ruins of Panama Viejo , it was sacked by the Welsh pirate Henry Morgan in 1671 , and resettled to nearby Casco Viejo , in 1673 . 1520 Hato Mayor del Rey Hato Mayor Dominican Republic 1515 Cumaná Sucre Venezuela Oldest continuously inhabited European established settlement in Venezuela . 1521 San Juan Puerto Rico United States Oldest continuously inhabited European established settlement in Puerto Rico , and in the United States . Oldest continuously inhabited state or territorial capital in the United States . 1524 Granada Granada Nicaragua Oldest continuously inhabited European established settlement in Nicaragua . 1524 Tecpán Guatemala Chimaltenango Guatemala First capital of Guatemala and oldest continuously inhabited European established settlement in Guatemala . 1524 Trujillo Colón Honduras Oldest continuously inhabited European established settlement in Honduras . 1525 Santa Marta Magdalena Colombia Oldest continuously inhabited European established settlement in Colombia . 1525 Acapulco Guerrero Mexico ( 4 ) 1525 San Salvador San Salvador El Salvador Founded in 1525 , rebuilt and changed locations twice afterwards ( 1528 and 1545 ) and oldest continuously inhabited European established settlement in El Salvador . 1526 Acámbaro Guanajuato Mexico 1526 Chimaltenango Chimaltenango Guatemala 1528 San Cristóbal de las Casas Chiapas Mexico Originally called Villa Real de Chiapa . 1528 Camagüey Camagüey Province Cuba Founded in 1515 the northern coast of Camagüey as `` Puerto del Príncipe '' , but moved in 1528 to present location . 1529 Maracaibo Zulia Venezuela 1530 San Blas Nayarit Mexico By Nuño Beltrán ( 5 ) 1531 Puebla Puebla Mexico by Fr . Toribio de Benavente ( `` Motolinía '' ) on 16 April ( 6 ) 1532 Oaxaca Oaxaca Mexico 1532 Piura Piura Peru 1532 São Vicente São Paulo Brazil Oldest continuously inhabited European established settlement in Brazil , oldest Portuguese established settlement in the New World . 1532 Tepic Nayarit Mexico As capital of Nueva Galicia ( 7 ) 1533 Cananéia São Paulo Brazil Second Oldest City in Brazil 1533 Cartagena de Indias Bolívar Colombia 1534 Otavalo Imbabura Ecuador 1534 Quito Pichincha Ecuador Oldest continuously inhabited European established settlement in Ecuador . 1534 Spanish Town Saint Catherine Jamaica Founded by the Spanish as Santiago de la Vega or St. Jago de la Vega . Oldest continuously inhabited European established settlement in Jamaica . 1534 Trujillo La Libertad Peru Oldest continuously inhabited European established settlement in Peru . 1535 Lima Lima Peru 1535 Igarassu Pernambuco Brazil Site of first European settlement in Brazil , the feitoria of Igarassu , in 1516 . 1535 Olinda Pernambuco Brazil One of the best - preserved colonial cities in Brazil . 1535 Vila Velha Espírito Santo Brazil 1535 Paria Oruro Bolivia First Spanish settlement in Bolivia 1536 Santiago de Cali Valle del Cauca Colombia 1536 Popayán Cauca Colombia 1536 San Pedro Sula Cortés Honduras 1536 Tupiza Potosí Bolivia 1537 Asunción Paraguay Oldest continuously inhabited European established settlement in Paraguay . 1537 Recife Pernambuco Brazil Capital of the state of Pernambuco . It is the oldest city among Brazil 's current state capitals . 1538 Bogotá Cundinamarca Colombia 1538 Guayaquil Guayas Ecuador 1538 Iguape São Paulo Brazil 1538 Sucre Chuquisaca Bolivia Originally called Ciudad de la Plata de la Nueva Toledo and the oldest continuously inhabited European established settlement in Bolivia . 1539 Tunja Boyacá Colombia 1539 Vélez Santander Colombia 1539 Pasto Nariño Colombia 1540 Arequipa Arequipa Peru 1540 Ayacucho Ayacucho Peru 1540 Campeche Campeche Mexico 1540 Yuriria Guanajuato Mexico 1540 Mompox Bolivar Colombia 1540 Supía Caldas Colombia 1540 Campeche Campeche Mexico Founded on the site of Mayan village Kimpech . 1541 Huánuco Huánuco Peru 1541 Moquegua Moquegua Peru 1541 Santiago Santiago Chile Oldest continuously inhabited European established settlement in Chile . 1541 Santafé de Antioquia Antioquia Colombia 1542 Guadalajara Jalisco Mexico 1542 Genaro Codina Zacatecas Mexico 1542 San Miguel de Allende Guanajuato Mexico 1542 Mérida Yucatan Mexico Built on the site of Mayan city T'ho . 1542 San Luis de la Paz Guanajuato Mexico 1543 Antigua Guatemala Sacatepéquez Guatemala 1543 Cobán Alta Verapaz Guatemala 1543 Santa Cruz Verapaz Alta Verapaz Guatemala 1545 Potosí Potosí Bolivia 1545 San Juan de los Remedios Villa Clara Province Cuba Remedios has the most uncertain foundation date in Cuba , 1545 has been accepted because it is when the village erected its town hall , but its origin has been studied and documented back to 1513 . 1545 Riohacha La Guajira Colombia 1546 Santos São Paulo Brazil 1546 Neyba Bahoruco Dominican Republic 1546 Tepezalá Aguascalientes Mexico 1548 Asientos Aguascalientes Mexico 1548 La Paz La Paz Bolivia 1548 Pánuco Zacatecas Mexico 1548 Zacatecas Zacatecas Mexico 1549 Salvador Bahia Brazil 1550 Concepción Concepción Chile 1550 Valledupar Cesar Colombia 1550 Ibagué Tolima Colombia 1551 Vitória Espírito Santo Brazil 1551 Mocoa Putumayo 1552 Sonsonate Sonsonate El Salvador 1553 Santiago del Estero Santiago del Estero Argentina Oldest continuously inhabited European established settlement in Argentina . 1553 São Bernardo do Campo São Paulo Brazil 1554 Embu São Paulo Brazil 1554 São Paulo São Paulo Brazil 1555 Saín Alto Zacatecas Mexico 1556 Chalchihuites Zacatecas Mexico 1557 Cuenca ( Santa Ana de los Cuatro Rios de Cuenca ) Azuay Ecuador 1557 Santo Amaro Bahia Brazil 1558 Mérida Mérida Venezuela 1558 Londres Catamarca Argentina Second oldest continuously inhabited European established settlement in Argentina , though refunded and relocated several times . 1560 Mogi das Cruzes São Paulo Brazil 1560 Ipojuca Pernambuco Brazil 1561 Santa Cruz de la Sierra Santa Cruz Bolivia 1561 Mendoza Mendoza Argentina 1561 San Cristobal Táchira Venezuela 1561 Itanhaém São Paulo Brasil 1562 San Juan San Juan Argentina 1562 Río Grande Zacatecas Mexico 1562 Susticacán Zacatecas Mexico 1563 Cartago Cartago Costa Rica Oldest continuously inhabited European established settlement in Costa Rica . 1564 São Mateus Espírito Santo Brazil 1565 Rio de Janeiro Rio de Janeiro Brazil 1565 Saint Augustine Florida United States Oldest continuously inhabited European established settlement in the continental United States . Preceded by Puerto Rican colonies , Pensacola , Florida , which was destroyed in 1559 , and Fort Caroline , destroyed in 1565 . 1565 Tucumán Tucumán Argentina 1567 Caracas Capital District Venezuela 1568 Mazapil Zacatecas Mexico 1568 Goiana Pernambuco Brazil Declared vila in 1685 ; cidade in 1840 . 1568 Valaparaíso Zacatecas Mexico 1569 Santa Ana Santa Ana El Salvador Built over Mayan city of Sihuatehuacán . 1570 Jerez Zacatecas Mexico 1570 Sombrerete Zacatecas Mexico 1571 Cochabamba Cochabamba Bolivia 1572 Huancavelica Huancavelica Peru 1573 San German Puerto Rico United States Second oldest European settlement in Puerto Rico 1573 Córdoba Córdoba Argentina 1573 Santa Fé Santa Fé Argentina 1573 Buga Valle del Cauca Colombia 1574 Huaraz Ancash Peru 1574 Tarija Tarija Department Bolivia 1575 Aguascalientes Aguascalientes Mexico 1576 León Guanajuato Mexico 1577 Juayúa Sonsonate El Salvador 1578 Fort - Liberté Nord - Est Haiti Originally called Bayaha by the Spanish . Oldest continuously inhabited European established settlement in Haiti . 1578 Tegucigalpa Francisco Morazán Honduras 1579 Coamo Puerto Rico United States Third oldest European settlement in Puerto Rico . In the same area where the Taínos had had their village of Guayama . Coamo became officially a town in 1616 , and given the title of villa by Spanish Royal Decree in 1778 . 1580 Buenos Aires Argentina 1580 Santana de Parnaíba São Paulo Brasil 1580 Santo Domingo Xenacoj Sacatepéquez Guatemala 1582 Salta Salta Argentina 1583 St John 's Newfoundland and Labrador Canada Oldest continuously inhabited British settlement in the Americas . 1584 Roanoke North Carolina United States 1585 João Pessoa Paraíba Brazil 1587 Concepción del Oro Zacatecas Mexico 1588 Corrientes Corrientes Argentina 1590 São Cristóvão Sergipe Brazil First capital of Sergipe . Formerly known as Sergipe d'El Rei 1591 Jiménez del Teul Zacatecas Mexico 1591 Juan Aldama Zacatecas Mexico 1591 Paudalho Pernambuco Brazil 1591 La Rioja La Rioja Argentina 1593 San Salvador de Jujuy Jujuy Argentina 1594 Pinos Zacatecas Mexico 1594 San Luis San Luis Argentina 1596 Monterrey Nuevo León Mexico 1596 Villahermosa Tabasco Mexico Originally called Villa Felipe II . 1597 Portobelo Colón Panama 1598 Parras Coahuila Mexico 1599 Natal Rio Grande do Norte Brazil 1599 Tadoussac Quebec Canada Oldest continuously inhabited French established settlement in the Americas , oldest European established settlement in Quebec . 1600 Facatativá Cundinamarca Colombia 1600 Zipaquirá Cundinamarca Colombia 1602 David Chiriquí Province Panama 1603 Salamanca Guanajuato Mexico 1604 Port Royal Nova Scotia Canada Oldest continuously inhabited European established settlement in Nova Scotia . 1606 Bayaguana Monte Plata Dominican Republic 1606 Ibarra Imbabura Ecuador 1606 Oruro Oruro Bolivia 1607 Jamestown Virginia United States First permanent English established settlement in the Americas . 1608 Quebec City Quebec Canada 1609 Fortaleza Ceará Brazil 1610 Kecoughtan Virginia United States 1524 León León Nicaragua Original location ( now known as the ruins of Leon Viejo ) on the south - western shore of Lago Managua founded in 1524 , but destroyed by earthquakes , and resettled 20 miles west , in 1610 , to its present - day location at Leon . 1610 Santa Fe New Mexico United States Oldest continuously inhabited state or territorial capital in the continental United States . ( 8 ) 1610 Harbour Grace Newfoundland and Labrador Canada 1611 Marechal Deodoro , Alagoas Alagoas Brazil 1612 São Luís Maranhão Brazil Capital of Maranhão . 1612 St. George 's Bermuda Oldest continuously inhabited English established settlement in the Americas . 1612 Neiva Huila Colombia 1613 Penedo Alagoas Brazil 1613 Hopewell Virginia United States Oldest continuously inhabited English settlement in North America . Founded in 1613 as Bermuda City by Thomas Dale . 1614 Albany , New York New York United States Oldest US settlement north of Virginia and second oldest state or territorial capital in the continental United States , incorporated 1686 1614 Sirinhaém Pernambuco Brazil Declared vila in 1627 ; cidade in 1892 . 1615 Cabo Frio Rio de Janeiro Brazil 1615 Taos New Mexico United States 1615 Ipiales Nariño Colombia 1616 Belém Pará Brazil Capital of Pará . 1616 Medellín Antioquia Colombia Founded by Francisco de Herrera y Campuzano 1616 Arecibo Puerto Rico United States 1617 Jersey City , New Jersey New Jersey United States Pavonia , New Netherland 1618 Cabo de Santo Agostinho Pernambuco Brazil Declared vila in 1811 ; cidade in 1877 . 1620 Ojocaliente Zacatecas Mexico 1620 Plymouth Massachusetts United States 1622 Bucaramanga Santander Colombia 1623 Dover New Hampshire United States 1623 Gloucester Massachusetts United States 1624 Old Road Saint Christopher Saint Kitts and Nevis Oldest continuously inhabited British established settlement in the Caribbean , First successful ' non-Spanish ' established settlement in the Caribbean . 1624 Villa Soriano Soriano Uruguay Oldest continuously inhabited European established settlement in Uruguay . 1625 New Amsterdam New York United States Now New York City . 1625 Quincy Massachusetts United States 1626 Salem Massachusetts United States 1626 Vitória de Santo Antão Pernambuco Brazil Declared vila in 1811 ; cidade in 1843 . 1627 Basseterre Saint Christopher Saint Kitts and Nevis Oldest continuously inhabited French established settlement in the Caribbean . 1628 Bridgetown Saint Michael Barbados Second oldest continuously inhabited English established settlement in the Caribbean . 1630 Boston Massachusetts United States 1630 Paramaribo Paramaribo Suriname Oldest continuously inhabited European established settlement in Suriname . 1630 Speightstown Saint Peter Barbados 1631 Biddeford Maine United States 1631 Hidalgo del Parral Chihuahua Mexico 1631 Saint John New Brunswick Canada 1632 Batopilas Chihuahua Mexico 1632 Williamsburg Virginia United States 1632 St. John 's Antigua Antigua and Barbuda 1634 Green Bay Wisconsin United States Oldest continuously inhabited French established settlement in the United States . 1634 St. Mary 's City Maryland United States 1634 Trois - Rivières Quebec Canada 1634 Willemstad Curaçao Netherlands Oldest continuously inhabited Dutch established settlement in the Caribbean . 1635 Concord Massachusetts United States 1635 Old Saybrook Connecticut United States Original Dutch settlement called Kievits Hoek . 1636 Springfield Massachusetts United States 1636 Providence Rhode Island United States 1637 Hartford Connecticut United States ( 9 ) 1638 Belize City Belize Belize Oldest continuously inhabited European established settlement in Belize . Original Mayan city called Holzuz . 1638 Fort - de-France Martinique Originally called Fort Saint Louis . 1638 New Haven Connecticut United States ( 10 ) 1638 Wilmington Delaware United States Grew from Fort Christina , part of the New Sweden colony . Oldest continuously inhabited Swedish established settlement in the Americas . 1638 Cambridge Massachusetts United States 1639 Rincón de Romos Aguascalientes Mexico 1639 ( prior to ) St. Marks Florida United States ( 11 ) 1639 Barnstable Massachusetts United States Second - oldest municipality and only city on Cape Cod 1639 Bridgeport Connecticut United States 1639 Guilford Connecticut United States Location of the Henry Whitfield House , the oldest house in Connecticut and the oldest stone house in New England 1639 Milford Connecticut United States 1639 Newport Rhode Island United States 1640 Tumaco Nariño Colombia 1642 Montreal Quebec Canada 1642 Lexington Massachusetts United States ( 12 ) 1642 Warwick Rhode Island United States 1643 Basse - Terre Guadeloupe France Territorial capital . 1643 Dolores Hidalgo Guanajuato Mexico 1644 Salvatierra Guanajuato Mexico 1646 New London Connecticut United States 1648 Alcântara Maranhão Brazil 1648 Paranaguá Paraná Brazil 1649 Annapolis Maryland United States 1650 Castries Castries Saint Lucia 1650 Saint George 's Saint George Grenada 1651 Norwalk Connecticut United States 1654 Vieux Fort Vieux Fort Saint Lucia 1659 Ciudad Juárez Chihuahua Mexico 1659 El Paso Texas United States 1660 Charlestown Nevis St Kitts & Nevis 1660 Placentia Newfoundland and Labrador Canada French Capital until 1713 , originally called Plaisance 1660 Rye New York United States 1664 Cayenne French Guiana France Oldest continuously inhabited European established settlement in French Guiana . 1664 Quibdó Chocó Colombia 1665 Port - de-Paix Nord - Ouest Haiti 1666 Codrington Barbuda Antigua and Barbuda 1666 Newark New Jersey United States 1667 Paraty Rio de Janeiro Brazil 1668 Sault Ste . Marie Michigan United States ( 13 ) , oldest city in Michigan . 1670 Boqueirão Paraíba Brazil 1670 Cap - Haïtien Nord Haiti Originally called `` Cap - Français '' 1670 Charleston South Carolina United States 1672 Charlotte Amalie , St. Thomas U.S. Virgin Islands United States Oldest permanent European settlement in Saint Thomas island . Oldest continuously inhabited Danish established settlement in the Americas . 1673 Kingston Ontario Canada Grew from Fort Frontenac . Continuously inhabited since 1784 . 1673 San José de Gracia Aguascalientes Mexico 1673 Worcester Massachusetts United States 1674 Cachoeira Bahia Brazil 1674 Waterbury Connecticut United States 1677 Crosswicks New Jersey United States Quaker settlement . Continuously inhabited since founding . 1680 South Orange New Jersey United States Grew from Newark ( later Orange ) . 1680 Colonia del Sacramento Colonia Uruguay 1681 Cockburn Town Turks and Caicos Islands 1681 Philadelphia Pennsylvania United States 1682 Norfolk Virginia United States 1682 São Borja Rio Grande do Sul Brazil 1683 Dover Delaware United States 1685 Escada Pernambuco Brazil 1686 Trinidad Beni Department Bolivia 1687 New Britain Connecticut United States 1687 São Luiz Gonzaga Rio Grande do Sul Brazil 1687 São Miguel das Missões Rio Grande do Sul Brazil 1687 São Nicolau Rio Grande do Sul Brazil 1689 Marigot Saint Martin 1689 San Gil Santander Colombia 1690 Port of Spain Trinidad Trinidad and Tobago 1690 São Lourenço das Missões Rio Grande do Sul Brazil 1690 Santa Rosa de Viterbo Boyacá Colombia 1692 Villanueva Zacatecas Mexico 1693 Bom Jesus da Lapa Bahia Brazil 1693 Burlington New Jersey United States 1693 Curitiba Paraná Brazil 1693 Kingston St Andrew Jamaica 1695 Nassau New Providence Bahamas 1695 Saint - Marc Artibonite Haiti 1696 Assú Rio Grande do Norte Brazil Declared vila in 1766 ; cidade in 1845 . 1696 Rimouski Quebec Canada 1698 Ambato Tungurahua Ecuador 1698 Pensacola Florida United States Known for being the first European settlement in North America . 1699 Biloxi Mississippi United States 1699 Baton Rouge Louisiana United States 1700 Barreiras Bahia Brazil 1701 Detroit Michigan United States 1701 São João del Rei Minas Gerais Brazil 1702 Jesús María Aguascalientes Mexico 1702 Mobile Alabama United States 1703 Kaskaskia Illinois United States 1705 Bath North Carolina United States 1706 Albuquerque New Mexico United States 1706 Santo Ângelo Rio Grande do Sul Brazil 1709 Chihuahua Chihuahua Mexico 1710 Chatham New Jersey United States On land purchased in 1680 . 1710 New Bern North Carolina United States Birthplace of Pepsi 1711 Beaufort South Carolina United States 1711 Ouro Preto Minas Gerais Brazil 1714 Natchitoches Louisiana United States Oldest settlement in the Louisiana Purchase 1714 Antonina Paraná Brazil 1714 Laguna Santa Catarina Brazil 1714 Serro Minas Gerais Brazil 1715 ( prior to ) Kekionga Indiana United States Capital of the Miami tribe . 1716 Natchez Mississippi United States Dates to the founding of Fort Rosalie by the French. ( 14 ) 1717 Brejo do Cruz Paraíba Brazil 1717 Zacatecas Zacatecas Mexico 1717 Westborough Massachusetts United States One Hundredth Town in Massachusetts 1718 New Orleans Louisiana United States 1718 Rio de Contas Bahia Brazil 1718 San Antonio Texas United States 1718 Tiradentes Minas Gerais Brazil 1719 Trenton New Jersey United States 1721 Cortazar Guanajuato Mexico 1722 Edenton North Carolina United States 1723 Guaynabo Puerto Rico United States Declared pueblo in 1723 ; municipio in 1768 . 1724 Brattleboro Vermont United States Grew out of Fort Dummer . 1725 Concord New Hampshire United States 1726 Florianópolis Santa Catarina Brazil 1726 Montevideo Montevideo Uruguay 1727 Cuiabá Mato Grosso Brazil 1727 Goiás Goiás Brazil 1727 Pirenópolis Goiás Brazil 1728 Fredericksburg Virginia United States 1728 Inhambupe Bahia Brazil 1728 Nuuk Greenland Norse colony was originally called Godthab . Oldest continuously inhabited European established settlement in Greenland . 1729 Baltimore Maryland United States 1730 Roseau Saint George Dominica 1732 Fredericton New Brunswick Canada Originally called Ste . Anne 's Point . 1732 Vincennes Indiana United States 1733 Morretes Paraná Brazil 1733 Pau dos Ferros Rio Grande do Norte Brazil 1733 Richmond Virginia United States ( 15 ) 1733 Savannah Georgia United States 1733 Cúcuta Norte de Santander Colombia 1736 Augusta Georgia United States 1737 Rio Grande Rio Grande do Sul Brazil 1738 Fort Rouge Manitoba Canada Now Winnipeg , Manitoba . 1738 San José San José Costa Rica 1740 Santa Rosalía de Camargo Chihuahua Mexico 1740 Portalegre Rio Grande do Norte Brazil 1740 San Felipe de Puerto Plata Puerto Plata Dominican Republic 1741 Viamão Rio Grande do Sul Brazil 1743 Canguaretama Rio Grande do Norte Brazil Declared vila in 1858 ; cidade in 1885 . 1748 Caicó Rio Grande do Norte Brazil Declared vila in 1788 ; cidade in 1868 . 1749 Alexandria Virginia United States 1749 San Ignacio de Velasco Santa Cruz Department Bolivia 1749 Port - au - Prince Ouest Haiti 1749 Halifax Nova Scotia Canada 1749 Windsor Ontario Canada Oldest continually - inhabited settlement in Canada west of Montreal 1751 Manchester New Hampshire United States Former American textile capital - Named after Manchester , England 1752 Buíque Pernambuco Brazil 1752 Patos Paraíba Brazil Declared vila in 1832 ; cidade in 1903 . 1752 Tubac Arizona United States 1754 Augusta Maine United States 1755 Charlotte North Carolina United States 1756 Salto Salto Uruguay 1756 Santa Bárbara de Samaná Samaná Dominican Republic 1756 Yauco Puerto Rico United States 1757 Estância Sergipe Brazil 1758 Pittsburgh Pennsylvania United States 1758 Macapá Amapá Brazil 1760 Arês Rio Grande do Norte Brazil 1760 Sabana de la Mar Hato Mayor Dominican Republic 1761 Sacaba Cochabamba Department Bolivia 1762 Kingstown St Vincent Saint Vincent and the Grenadines 1762 Parnaíba Piauí Brazil 1762 Shepherdstown West Virginia United States Originally known as Mecklenburg . 1762 Allentown Pennsylvania United States Incorporated as Northamptontown . 1762 Baía da Traição Paraíba Brazil 1763 Burlington Vermont United States 1763 Pánfilo Natera Zacatecas Mexico 1763 Ellsworth Maine United States 1763 Philipsburg Sint Maarten Netherlands 1763 St. Louis Missouri United States 1764 Charlottetown Prince Edward Island Canada 1764 Pointe - à - Pitre Grand Terre Guadeloupe 1765 Port Elizabeth Grenadines Saint Vincent and the Grenadines 1765 Portsmouth Saint John Dominica 1767 Ceará - Mirim Rio Grande do Norte Brazil 1767 Araioses Maranhão Brazil 1769 Elizabethton Tennessee United States 1769 Falmouth Trelawny Jamaica 1769 San Diego California United States Grew from Presidio of San Diego 1769 Lapa Paraná Brazil 1770 Monterey California United States Grew from Presidio of Monterey . Original capital of California ( 16 ) 1770 Araxá Minas Gerais Brazil 1771 Calvillo Aguascalientes Mexico 1772 Porto Alegre Rio Grande do Sul Brazil 1775 Tucson Arizona United States 1774 Castro Paraná Brazil 1775 Lexington Kentucky United States 1775 Boonesborough Kentucky United States Grew from Fort Boonesborough , built by pioneer Daniel Boone . - 1775 São Lourenço da Mata Pernambuco Brazil District status in 1775 ; village status in 1884 ; municipality status in 1890 1776 San Francisco California United States 1776 Sincelejo Sucre Colombia 1777 San Jose California United States Originally known as El Pueblo de San José de Guadalupe , the first town in the Spanish colony of Nueva California , which later became Alta California . 1777 Montería Cordoba Colombia 1778 Corumbá Mato Grosso do Sul Brazil 1778 Louisville Kentucky United States Grew from Fort Nelson , established by explorer George Rogers Clark . 1778 San Francisco de Macorís Duarte Dominican Republic 1779 Jonesborough Tennessee United States Later organized as the lost State of Franklin with Jonesborough as capital 1784 . 1779 Nashville Tennessee United States Grew from Fort Nashborough 1780 Codó Maranhão Brazil Declared vila in 1833 ; cidade in 1896 . 1780 Las Matas de Farfán San Juan Dominican Republic 1780 Arauca Arauca Colombia 1781 Montpelier Vermont United States 1781 Los Angeles California United States 1782 Catu Bahia Brazil 1782 Georgetown Demerara - Mahaica Guyana Originally called La Nouvelle Ville . 1783 Vitória da Conquista Bahia Brazil 1784 San Fernando Trinidad Trinidad and Tobago 1785 Harrisburg Pennsylvania United States 1785 North Battleford Saskatchewan Canada 1785 fur trading post . 1877 Battleford is capital of the North West Territories . North Battleford incorporated as a city ( population 5000 + ) 1913 . 1785 Asheville North Carolina United States 1785 Gustavia Saint Barthélemy 1785 Huntington West Virginia United States 1785 Sydney Nova Scotia Canada 1786 Columbia South Carolina United States 1786 Escada Pernambuco Brazil Declared vila in 1854 ; cidade in 1873 . 1786 Florissant Missouri United States Originally known as St. Ferdinand . 1786 Frankfort Kentucky United States 1786 Portland Maine United States 1787 Boa Ventura Paraíba Brazil 1788 Marietta Ohio United States 1788 Cincinnati Ohio United States 1788 Charleston West Virginia United States Grew from Fort Lee . ( 17 ) 1788 Mercedes Soriano Uruguay 1789 Buffalo New York United States 1789 Itambé Pernambuco Brazil Declared vila in 1867 ; cidade in 1879 . 1790 Hamilton Bermuda 1790 Washington District of Columbia United States 1791 Jacksonville Florida United States Known as `` Cowford '' . 1791 Knoxville Tennessee United States 1791 Bangor Maine United States 1792 Raleigh North Carolina United States 1793 Sherbrooke Quebec Canada 1793 Toronto Ontario Canada 1794 Fort Wayne Indiana United States 1795 Edmonton Alberta Canada Grew from Fort Edmonton . 1795 Erie Pennsylvania United States Grew from the French Fort Presque Isle . 1795 Maryville Tennessee United States Grew from the American Fort Craig . 1796 Cleveland Ohio United States 1796 Oranjestad Aruba Netherlands 1797 Chaguanas Trinidad Trinidad and Tobago 1797 Franklinton Ohio United States Eventually absorbed by Columbus , Ohio . 1799 Araruama Rio de Janeiro Brazil 1800 Hull Quebec Canada Formerly known as Wrightville . 1800 Sonsón Antioquia Colombia 1802 Chapadinha Maranhão Brazil 1802 Santa Cruz de Barahona Barahona Dominican Republic 1803 Chicago Illinois United States Grew from Fort Dearborn . 1805 Huntsville Alabama United States 1807 Hot Springs Arkansas United States 1809 Água Preta Pernambuco Brazil Declared vila in 1846 ; cidade in 1895 . 1810 Guarapuava Paraná Brazil 1810 Manchester New Hampshire United States 1810 Pilão Arcado Bahia Brazil 1810 San Bernardino California United States 1811 Garanhuns Pernambuco Brazil 1811 Astoria Oregon United States 1812 Columbus Ohio United States 1812 Pelotas Rio Grande do Sul Brazil Declared vila in 1832 ; cidade in 1835 . 1813 Capela Sergipe Brazil 1813 Chisec Alta Verapaz Guatemala 1813 Barranquilla Atlántico Colombia 1815 Areia Paraíba Brazil 1815 Hamilton Ontario Canada 1816 Alagoinhas Bahia Brazil 1816 Chattanooga Tennessee United States Originally named Ross 's Landing . 1816 Saginaw Michigan United States 1816 Savaneta Aruba Netherlands 1817 Fort Smith Arkansas United States 1818 Itaguaí Rio de Janeiro Brazil 1819 Montgomery Alabama United States Near the site of the earlier French Fort Toulouse . 1819 Springfield Illinois United States 1819 Managua Managua Nicaragua 1819 Memphis Tennessee United States Near the site of the earlier French Fort Prudhomme . 1819 Palmeira Paraná Brazil 1819 Tuscaloosa Alabama United States Former state capital , grew from former Native American settlements beginning in 1580 . ( 18 ) 1820 Cotegipe Bahia Brazil 1821 Little Rock Arkansas United States 1821 Indianapolis Indiana United States 1821 Jefferson City Missouri United States 1821 Decatur Alabama United States 1822 Ponta Grossa Paraná Brazil 1822 Jackson Mississippi United States 1823 Tampa Florida United States Grew from earlier military post Fort Brooke . 1824 Vancouver Washington United States 1824 Tallahassee Florida United States 1825 Vicksburg Mississippi United States 1825 Grand Rapids Michigan United States 1825 Syracuse New York United States incorporated as village ; received city charter in 1847 1826 Ipiranga Paraná Brazil 1826 London Ontario Canada 1826 Bytown Ontario Canada Now Ottawa , Ontario . 1827 Fort Leavenworth Kansas United States 1827 St. Andrews Florida United States Now part of Panama City 1831 Greenville South Carolina United States 1831 Piracanjuba Goiás Brazil 1832 Goianinha Rio Grande do Norte Brazil 1828 Key West Florida United States 1832 Touros Rio Grande do Norte Brazil 1833 Bananeiras Paraíba Brazil 1833 Juazeiro Bahia Brazil 1833 Kitchener Ontario Canada Originally called Berlin . 1833 Milwaukee Wisconsin United States 1833 Nazaré da Mata Pernambuco Brazil Declared vila in 1833 ; cidade in 1850 . 1833 Rio Formoso Pernambuco Brazil Declared vila in 1833 ; cidade in 1850 . 1833 Vassouras Rio de Janeiro Brazil 1835 Austin Texas United States 1835 Barra do Corda Maranhão Brazil 1835 Curupuru Maranhão Brazil Declared vila in 1841 ; cidade in 1920 . 1836 Davenport Iowa United States 1836 Oshawa Ontario Canada 1836 Shreveport Louisiana United States 1836 Madison Wisconsin United States 1836 Tulsa Oklahoma United States The Lochapoka named their new settlement `` Tulasi , '' meaning `` old town '' 1837 Glória do Goitá Pernambuco Brazil Declared vila in 1877 ; cidade in 1884 . 1837 Lansing Michigan United States 1837 Houston Texas United States 1838 Divina Pastora Sergipe Brazil 1838 Kansas City Missouri United States 1838 St Paul Minnesota United States 1839 Santa Rita Paraíba Brazil Declared vila in 1890 ; cidade in 1924 . 1840 Summerside Prince Edward Island Canada 1840 Villavicencio Meta Colombia 1841 Cedar Rapids Iowa United States 1841 Dallas Texas United States 1842 Piatã Bahia Brazil 1842 Salem Oregon United States 1843 Atlanta Georgia United States Originally known as Terminus , later renamed Marthasville . Acquired the name Atlanta in 1847 . 1843 Des Moines Iowa United States 1843 Stanley East Falkland Falkland Islands 1843 Uruguaiana Rio Grande do Sul Brazil Declared vila in 1846 ; cidade in 1874 . 1843 Victoria British Columbia Canada 1844 Lençóis Bahia Brazil 1845 Araruna Paraíba Brazil 1845 Portland Oregon United States 1847 Alagoa Grande Paraíba Brazil Declared vila in 1865 ; cidade in 1908 . 1847 Salt Lake City Utah United States Originally known as Great Salt Lake City . 1848 Caruaru Pernambuco Brazil First municipality in the ( Agreste ) region of Pernambuco state , Brazil . 1848 Rio Verde Goiás Brazil 1848 Sacramento California United States 1849 Provo Utah United States 1849 Manizales Caldas Colombia 1851 San Luis Colorado United States 1851 Seattle Washington United States 1851 Jericó Antioquia Colombia 1852 Mossoró Rio Grande do Norte Brazil 1852 São José dos Pinhais Paraná Brazil 1852 Colón Colón Panama 1853 Olympia Washington United States 1854 Omaha Nebraska United States 1854 Anajatuba Maranhão Brazil 1854 Topeka Kansas United States 1855 Aracaju Sergipe Brazil 1856 Lincoln Nebraska United States Originally called Lancaster . 1856 O'Fallon Missouri United States 1856 Sioux Falls South Dakota United States 1857 Boquim Sergipe Brazil 1858 Carson City Nevada United States 1858 Denver Colorado United States 1859 Yankton South Dakota United States 1860 Chico California United States 1863 Boise Idaho United States 1863 Wichita Kansas United States 1864 Casper Wyoming United States Originally called Platte Bridge Station . 1864 Helena Montana United States 1864 Salinas California United States ( 19 ) 1866 Prince Albert Saskatchewan Canada Settled by Rev. James Nisbet . Incorporated as city ( population 5000 + ) October 8 , 1904 1867 Cheyenne Wyoming United States 1867 Gameleira Pernambuco Brazil 1867 Minneapolis Minnesota United States 1868 Colinas Maranhão Brazil Declared vila in 1870 ; cidade in 1891 . 1868 Phoenix Arizona United States 1870 Afogados da Ingazeira Pernambuco Brazil 1870 Campo Largo Paraná Brazil 1870 Puerto Limon Limon Costa Rica 1871 Águas Belas Pernambuco Brazil 1871 Alto Parnaíba Maranhão Brazil 1871 Birmingham Alabama United States 1871 Colorado Springs Colorado United States 1871 Fargo North Dakota United States 1871 Imbituva Paraná Brazil 1871 São João do Triunfo Paraná Brazil 1872 Anniston Alabama United States 1872 Bismarck North Dakota United States 1872 Tibagi Paraná Brazil 1873 Jaboatão dos Guararapes Pernambuco Brazil First settlement in 1593 ; village status in 1873 ; city status in 1884 1873 Timbaúba Pernambuco Brazil Declared vila in 1879 ; cidade in 1884 . 1875 Orlando Florida United States 1875 Calgary Alberta Canada Grew from Fort Calgary 1875 Humboldt Saskatchewan Canada Incorporated as a city ( population 5000 + ) November 7 , 2000 1876 Boa Vista Paraíba Brazil 1876 Cajapió Maranhão Brazil 1876 Rapid City South Dakota United States 1877 Billings Montana United States 1877 Jaquimeyes Barahona Dominican Republic 1878 Coeur d'Alene Idaho United States 1878 Colombo Paraná Brazil 1879 Vicência Pernambuco Brazil Declared vila in 1891 ; cidade in 1928 . 1880 Pierre South Dakota United States 1881 Juneau Alaska United States 1881 Moose Jaw Saskatchewan Canada Incorporated as a city ( population 5000 + ) November 1903 . 1882 Brandon Manitoba Canada 1882 Mao Valverde Dominican Republic 1882 Restauración Dajabón Dominican Republic 1882 Yorkton Saskatchewan Canada The York Farmers ' Colonization Company Limited settlement May 12 , 1882 . City ( population 5000 + ) incorporated February 1 , 1928 . 1882 Swift Current Saskatchewan Canada Canadian Pacific Railway arrival December 10 , 1882 . City ( population 5000 + ) incorporated January 15 , 1914 . 1882 Regina Saskatchewan Canada Settlement first named Pile O ' Bones , and renamed Regina . Capital city of SK . Incorporated as a city ( population 5000 + ) June 19 , 1903 1882 Rio Branco Acre Brazil 1883 Saskatoon Saskatchewan Canada Temperance Colony founded at Nutana . Riversdale , Nutana , and Saskatoon incorporated as a city ( population 5000 + ) in 1906 . 1884 Melfort Saskatchewan Canada Stoney Creek Settlement began in 1884 . Incorporated as a city ( population 5000 + ) on July 1 , 1907 . 1886 Vancouver British Columbia Canada 1887 Gulfport Mississippi United States ( 20 ) 1888 Virginia Beach Virginia United States Grew from Seatack community . 1889 Oklahoma City Oklahoma United States 1889 Whiting Indiana United States 1890 Ijuí Rio Grande do Sul Brazil 1892 Aliança Pernambuco Brazil Declared vila in 1909 ; cidade in 1928 . 1892 Catende Pernambuco Brazil Created in 1892 as a district of Palmares . Autonomous municipality in 1909 . 1892 Estevan Saskatchewan Canada CPR arrives 1893 . Incorporated as city ( population 5000 + ) March 1 , 1957 1892 Guayaramerín Beni Bolivia 1892 Restauración Dajabón Dominican Republic 1892 Vernon British Columbia Canada 1893 Araripina Pernambuco Brazil Created in 1893 as a district of Ouricuri . Autonomous municipality in 1928 . 1893 Catuípe Rio Grande do Sul Brazil 1894 Riberalta Beni Bolivia 1895 Traverse City Michigan United States 1896 Condado Pernambuco Brazil Declared cidade in 1958 . 1896 Inhumas Goiás Brazil 1896 Miami Florida United States 1896 Santa Catalina la Tinta Alta Verapaz Guatemala 1897 Jequié Bahia Brazil 1897 Nelson British Columbia Canada 1898 Weyburn Saskatchewan Canada Signal Hill settlement . Weyburn incorporated as a city ( population 5000 + ) 1913 . 1898 Chetumal Quintana Roo Mexico Originally called Payo Obispo . 1899 Porto Acre Acre Brazil 1900 Afrânio Pernambuco Brazil Created in 1900 as a district of Petrolina . Autonomous municipality in 1963 . 1901 Fairbanks Alaska United States 1902 Florencia Caquetá Colombia 1903 Lloydminster Saskatchewan Canada Brittania colony settled by Rev. Exton Lloyd and Rev. Isaac Barr . Incorporated as a city ( population 5000 + ) in 1958 . 1904 Cruzeiro do Sul Acre Brazil 1904 Grytviken South Georgia 1904 Sena Madureira Acre Brazil 1904 Xapuri Acre Brazil 1906 Cobija Pando Bolivia 1906 Feijó Acre Brazil 1907 Melville Saskatchewan Canada Incorporated as a city ( population 5000 + ) August 1 , 1960 1907 Tarauacá Acre Brazil 1908 São Mateus do Sul Paraná Brazil 1909 Estreito Maranhão Brazil 1910 Brasiléia Acre Brazil 1910 Kindersley Saskatchewan Canada 1910 Porto Walter Acre Brazil 1910 Villazón Potosí Bolivia 1911 Las Vegas Nevada United States 1914 Anchorage Alaska United States 1915 Yopal Casanare Colombia 1928 Leticia Amazonas Colombia 1929 Pabellón de Arteaga Aguascalientes Mexico 1930 Puerto Carreño Vichada Colombia 1931 Loreto Zacatecas Mexico 1935 Yellowknife Northwest Territories Canada 1935 Mitú Vaupés Colombia 1938 San José del Guaviare Guaviare Colombia 1942 Iqaluit Nunavut Canada Originally called Frobisher Bay . 1955 Freeport Grand Bahama Bahamas 1957 Ciudad del Este Alto Paraná Paraguay Originally called Puerto Flor de Lis . 1957 Rankin Inlet Nunavut Canada 1960 Brasília Distrito Federal Brazil Created in 1960 as the national capital . 1970 Belmopan Cayo Belize 1970 Linden Upper Demerara - Berbice Guyana City formed by combining the towns of Christianburg , MacKenzie , and Wismar . 1970 Cancún Quintana Roo Mexico Inírida Guainía Colombia Palmas Tocantins Brazil Was founded 1 year after the creation of the State of Tocantins . It 's the newest and smallest Brazilian capital city .
  Fact 0.0: Tlapacoya (Ixtapaluca, Mexico State, Mexico) was founded in 7500 BC.
  Fact 0.1: Puerto Hormiga Culture (Cartagena, Colombia) was founded in 4000 BC.
  Fact 0.2: Aspero (Norte Chico, Peru) was founded in 3710 BC.
  Fact 0.3: Caral (Norte Chico, Peru) was founded in 2627 BC.
  Fact 0.4: Kaminaljuyu (Guatemala city, Guatemala) was founded in 1500 BC.
  Fact 0.5: Cuicuilco (Mexico City, Mexico) was founded in 800 BC.
  Fact 0.6: Ticul (Yucatan, Mexico) was founded in 700 BC.
  Fact 0.7: Cholula (Puebla, Mexico) was founded in 500 BC.
  Fact 0.8: Teotihuacan (Mexico State, Mexico) was founded in 300 BC.
  Fact 0.9: Teotihuacan is in the Valley of Mexico.
  Fact 0.10: Mitla (Oaxaca, Mexico) was founded in 200.
  Fact 0.11: Acanceh (Yucatan, Mexico) was founded in 200.
  Fact 0.12: Cuenca (Azuay, Ecuador) was founded in 500.
  Fact 0.13: Ejutla (Oaxaca, Mexico) was founded in 524.
  Fact 0.14: Izamal (Yucatan, Mexico) was founded in 550.
  Fact 0.15: Cahokia (Illinois, United States) was founded in 600.
  Fact 0.16: Tula (Hidalgo, Mexico) was founded in 713.
  Fact 0.17: L'Anse aux Meadows (Newfoundland and Labrador, Canada) was founded in 1001.
  Fact 0.18: L'Anse aux Meadows is the oldest known European (Norse) settlement in the Americas.
  Fact 0.19: L'Anse aux Meadows was possibly founded by Leif Erikson as part of Vinland in 1001 AD.
  Fact 0.20: Acoma Pueblo and Taos Pueblo (New Mexico, United States) were founded in 1000.
  Fact 0.21: Motul (Yucatan, Mexico) was founded in 1050.
  Fact 0.22: Pachuca (Hidalgo, Mexico) was founded in 1050.
  Fact 0.23: Cusco (Cusco Province, Peru) was founded in 1100.
  Fact 0.24: Oraibi (Arizona, United States, Hopi Reservation) was founded in 1100.
  Fact 0.25: Ecatepec (Estado de Mexico, Mexico) was founded in 1168.
  Fact 0.26: Chimaulhuacan (Mexico State, Mexico) was founded in 1259.
  Fact 0.27: Xalapa (Veracruz, Mexico) was founded in 1313.
  Fact 0.28: Tenochtitlan (Mexico City, Mexico) was founded in 1325.
  Fact 0.29: Tenochtitlan was the largest pre-Columbian city in the Americas.
  Fact 0.30: Tenochtitlan was later called Mexico City.
  Fact 0.31: Zuni Pueblo (New Mexico, United States) was founded in 1450.
  Fact 0.32: Iximche (Chimaltenango, Guatemala) was founded in 1470.
  Fact 0.33: La Navidad (Nord-Est, Haiti) was founded in 1492.
  Fact 0.34: La Navidad was the first European settlement in the New World during the Age of Discovery.
  Fact 0.35: La Isabela (Puerto Plata, Dominican Republic) was founded in 1493.
  Fact 0.36: Santo Domingo (Distrito Nacional, Dominican Republic) was founded in 1498.
  Fact 0.37: Santo Domingo is the capital of the Dominican Republic.
  Fact 0.38: Santo Domingo is the oldest continuously inhabited European established settlement in the Americas.
  Fact 0.39: Santo Domingo was founded in 1498 by Bartholomew Columbus.
  Fact 0.40: Santa Cruz del Seibo (El Seibo, Dominican Republic) was founded in 1502.
  Fact 0.41: Azua de Compostela (Azua, Dominican Republic) was founded in 1504.
  Fact 0.42: Santiago de los Caballeros (Santiago, Dominican Republic) was founded in 1504.
  Fact 0.43: Cotui (Sanchez Ramirez, Dominican Republic) was founded in 1505.
  Fact 0.44: Salvaleon de Higuey (La Altagracia, Dominican Republic) was founded in 1506.
  Fact 0.45: Bonao (Monseñor Nouel, Dominican Republic) was founded in 1508.
  Fact 0.46: Caparra (Puerto Rico, United States) was founded in 1508.
  Fact 0.47: Caparra was the first city founded by Europeans in the United States, although not continuously inhabited.
  Fact 0.48: Caparra was abandoned in 1521 with the removal of the capital to San Juan.
  Fact 0.49: Santa Maria la Antigua del Darien (Uraba, Colombia) was founded in 1510.
  Fact 0.50: Santa Maria la Antigua del Darien was the first city founded by Europeans on the South American continent.
  Fact 0.51: Nombre de Dios (Colon, Panama) was founded in 1510.
  Fact 0.52: Nombre de Dios is the oldest continuously inhabited European established settlement in Panama.
  Fact 0.53: Baracoa (Guantanamo, Cuba) was founded in 1511.
  Fact 0.54: Baracoa is the oldest continuously inhabited European established settlement in Cuba.
  Fact 0.55: Baracoa is a former capital of Cuba.
  Fact 0.56: Bayamo (Granma, Cuba) was founded in 1513.
  Fact 0.57: Sancti Spiritus (Santi Spiritus, Cuba) was founded in 1514.
  Fact 0.58: Trinidad (Santi Spiritus, Cuba) was founded in 1514.
  Fact 0.59: Santiago (Santiago, Cuba) was founded in 1515.
  Fact 0.60: Santiago was the second capital of Cuba, after Baracoa and before Havana.
  Fact 0.61: Havana (Havana, Cuba) was founded in 1519.
  Fact 0.62: La Villa Rica de la Vera Cruz (Veracruz, Mexico) was founded in 1519.
  Fact 0.63: La Villa Rica de la Vera Cruz is the oldest continuously inhabited European established settlement in Mexico.
  Fact 0.64: Panama City (Panama, Panama) was founded in 1519.
  Fact 0.65: Panama City was the first European established city on the Pacific Coast of the Americas.
  Fact 0.66: Panama City was founded at the present day ruins of Panama Viejo.
  Fact 0.67: Panama City was sacked by the Welsh pirate Henry Morgan in 1671.
  Fact 0.68: Panama City was resettled to nearby Casco Viejo in 1673.
  Fact 0.69: Hato Mayor del Rey (Hato Mayor, Dominican Republic) was founded in 1520.
  Fact 0.70: Cumana (Sucre, Venezuela) was founded in 1515.
  Fact 0.71: Cumana is the oldest continuously inhabited European established settlement in Venezuela.
  Fact 0.72: San Juan (Puerto Rico, United States) was founded in 1521.
  Fact 0.73: San Juan is the oldest continuously inhabited European established settlement in Puerto Rico.
  Fact 0.74: San Juan is the oldest continuously inhabited European established settlement in the United States.
  Fact 0.75: San Juan is the oldest continuously inhabited state or territorial capital in the United States.
  Fact 0.76: Granada (Granada, Nicaragua) was founded in 1524.
  Fact 0.77: Granada is the oldest continuously inhabited European established settlement in Nicaragua.
  Fact 0.78: Tecpan Guatemala (Chimaltenango, Guatemala) was founded in 1524.
  Fact 0.79: Tecpan Guatemala was the first capital of Guatemala.
  Fact 0.80: Tecpan Guatemala is the oldest continuously inhabited European established settlement in Guatemala.
  Fact 0.81: Trujillo (Colon, Honduras) was founded in 1524.
  Fact 0.82: Trujillo is the oldest continuously inhabited European established settlement in Honduras.
  Fact 0.83: Santa Marta (Magdalena, Colombia) was founded in 1525.
  Fact 0.84: Santa Marta is the oldest continuously inhabited European established settlement in Colombia.
  Fact 0.85: Acapulco (Guerrero, Mexico) was founded in 1525.
  Fact 0.86: San Salvador (San Salvador, El Salvador) was founded in 1525.
  Fact 0.87: San Salvador was rebuilt and changed locations twice afterwards, in 1528 and 1545.
  Fact 0.88: San Salvador is the oldest continuously inhabited European established settlement in El Salvador.
  Fact 0.89: Acambaro (Guanajuato, Mexico) was founded in 1526.
  Fact 0.90: Chimaltenango (Chimaltenango, Guatemala) was founded in 1526.
  Fact 0.91: San Cristobal de las Casas (Chiapas, Mexico) was founded in 1528.
  Fact 0.92: San Cristobal de las Casas was originally called Villa Real de Chiapa.
  Fact 0.93: Camaguey (Camaguey Province, Cuba) was founded in 1528.
  Fact 0.94: Camaguey was founded in 1515 on the northern coast as Puerto del Principe.
  Fact 0.95: Camaguey was moved in 1528 to its present location.
  Fact 0.96: Maracaibo (Zulia, Venezuela) was founded in 1529.
  Fact 0.97: San Blas (Nayarit, Mexico) was founded in 1530 by Nuño Beltrán.
  Fact 0.98: Puebla (Puebla, Mexico) was founded in 1531 by Fr. Toribio de Benavente (Motolinia) on 16 April.
  Fact 0.99: Oaxaca (Oaxaca, Mexico) was founded in 1532.
  Fact 0.100: Piura (Piura, Peru) was founded in 1532.
  Fact 0.101: Sao Vicente (Sao Paulo, Brazil) was founded in 1532.
  Fact 0.102: Sao Vicente is the oldest continuously inhabited European established settlement in Brazil.
  Fact 0.103: Sao Vicente is the oldest Portuguese established settlement in the New World.
  Fact 0.104: Tepic (Nayarit, Mexico) was founded in 1532 as capital of Nueva Galicia.
  Fact 0.105: Cananeia (Sao Paulo, Brazil) was founded in 1533.
  Fact 0.106: Cananeia is the second oldest city in Brazil.
  Fact 0.107: Cartagena de Indias (Bolivar, Colombia) was founded in 1533.
  Fact 0.108: Otavalo (Imbabura, Ecuador) was founded in 1534.
  Fact 0.109: Quito (Pichincha, Ecuador) was founded in 1534.
  Fact 0.110: Quito is the oldest continuously inhabited European established settlement in Ecuador.
  Fact 0.111: Spanish Town (Saint Catherine, Jamaica) was founded in 1534 by the Spanish as Santiago de la Vega or St. Jago de la Vega.
  Fact 0.112: Spanish Town is the oldest continuously inhabited European established settlement in Jamaica.
  Fact 0.113: Trujillo (La Libertad, Peru) was founded in 1534.
  Fact 0.114: Trujillo is the oldest continuously inhabited European established settlement in Peru.
  Fact 0.115: Lima (Lima, Peru) was founded in 1535.
  Fact 0.116: Igarassu (Pernambuco, Brazil) was the site of the first European settlement in Brazil, the feitoria of Igarassu, in 1516.
  Fact 0.117: Igarassu was founded in 1535.
  Fact 0.118: Olinda (Pernambuco, Brazil) was founded in 1535.
  Fact 0.119: Olinda is one of the best-preserved colonial cities in Brazil.
  Fact 0.120: Vila Velha (Espirito Santo, Brazil) was founded in 1535.
  Fact 0.121: Paria (Oruro, Bolivia) was founded in 1535.
  Fact 0.122: Paria was the first Spanish settlement in Bolivia.
  Fact 0.123: Santiago de Cali (Valle del Cauca, Colombia) was founded in 1536.
  Fact 0.124: Popayan (Cauca, Colombia) was founded in 1536.
  Fact 0.125: San Pedro Sula (Cortes, Honduras) was founded in 1536.
  Fact 0.126: Tupiza (Potosi, Bolivia) was founded in 1536.
  Fact 0.127: Asuncion (Paraguay) was founded in 1537.
  Fact 0.128: Asuncion is the oldest continuously inhabited European established settlement in Paraguay.
  Fact 0.129: Recife (Pernambuco, Brazil) was founded in 1537.
  Fact 0.130: Recife is the capital of the state of Pernambuco.
  Fact 0.131: Recife is the oldest city among Brazil's current state capitals.
  Fact 0.132: Bogota (Cundinamarca, Colombia) was founded in 1538.
  Fact 0.133: Guayaquil (Guayas, Ecuador) was founded in 1538.
  Fact 0.134: Iguape (Sao Paulo, Brazil) was founded in 1538.
  Fact 0.135: Sucre (Chuquisaca, Bolivia) was founded in 1538.
  Fact 0.136: Sucre was originally called Ciudad de la Plata de la Nueva Toledo.
  Fact 0.137: Sucre is the oldest continuously inhabited European established settlement in Bolivia.
  Fact 0.138: Tunja (Boyaca, Colombia) was founded in 1539.
  Fact 0.139: Velez (Santander, Colombia) was founded in 1539.
  Fact 0.140: Pasto (Narino, Colombia) was founded in 1539.
  Fact 0.141: Arequipa (Arequipa, Peru) was founded in 1540.
  Fact 0.142: Ayacucho (Ayacucho, Peru) was founded in 1540.
  Fact 0.143: Campeche (Campeche, Mexico) was founded in 1540.
  Fact 0.144: Yuriria (Guanajuato, Mexico) was founded in 1540.
  Fact 0.145: Mompox (Bolivar, Colombia) was founded in 1540.
  Fact 0.146: Supia (Caldas, Colombia) was founded in 1540.
  Fact 0.147: Campeche was founded on the site of the Mayan village Kimpech.
  Fact 0.148: Huanuco (Huanuco, Peru) was founded in 1541.
  Fact 0.149: Moquegua (Moquegua, Peru) was founded in 1541.
  Fact 0.150: Santiago (Santiago, Chile) was founded in 1541.
  Fact 0.151: Santiago is the oldest continuously inhabited European established settlement in Chile.
  Fact 0.152: Santafe de Antioquia (Antioquia, Colombia) was founded in 1541.
  Fact 0.153: Guadalajara (Jalisco, Mexico) was founded in 1542.
  Fact 0.154: Genaro Codina (Zacatecas, Mexico) was founded in 1542.
  Fact 0.155: San Miguel de Allende (Guanajuato, Mexico) was founded in 1542.
  Fact 0.156: Merida (Yucatan, Mexico) was founded in 1542.
  Fact 0.157: Merida was built on the site of the Mayan city T'ho.
  Fact 0.158: San Luis de la Paz (Guanajuato, Mexico) was founded in 1542.
  Fact 0.159: Antigua Guatemala (Sacatepequez, Guatemala) was founded in 1543.
  Fact 0.160: Coban (Alta Verapaz, Guatemala) was founded in 1543.
  Fact 0.161: Santa Cruz Verapaz (Alta Verapaz, Guatemala) was founded in 1543.
  Fact 0.162: Potosi (Potosi, Bolivia) was founded in 1545.
  Fact 0.163: San Juan de los Remedios (Villa Clara Province, Cuba) was founded in 1545.
  Fact 0.164: San Juan de los Remedios has the most uncertain foundation date in Cuba.
  Fact 0.165: The date 1545 for San Juan de los Remedios was accepted because it is when the village erected its town hall.
  Fact 0.166: The origin of San Juan de los Remedios has been documented back to 1513.
  Fact 0.167: Riohacha (La Guajira, Colombia) was founded in 1545.
  Fact 0.168: Santos (Sao Paulo, Brazil) was founded in 1546.
  Fact 0.169: Neyba (Bahoruco, Dominican Republic) was founded in 1546.
  Fact 0.170: Tepezala (Aguascalientes, Mexico) was founded in 1546.
  Fact 0.171: Asientos (Aguascalientes, Mexico) was founded in 1548.
  Fact 0.172: La Paz (La Paz, Bolivia) was founded in 1548.
  Fact 0.173: Panuco (Zacatecas, Mexico) was founded in 1548.
  Fact 0.174: Zacatecas (Zacatecas, Mexico) was founded in 1548.
  Fact 0.175: Salvador (Bahia, Brazil) was founded in 1549.
  Fact 0.176: Concepcion (Concepcion, Chile) was founded in 1550.
  Fact 0.177: Valledupar (Cesar, Colombia) was founded in 1550.
  Fact 0.178: Ibague (Tolima, Colombia) was founded in 1550.
  Fact 0.179: Vitoria (Espirito Santo, Brazil) was founded in 1551.
  Fact 0.180: Mocoa (Putumayo) was founded in 1551.
  Fact 0.181: Sonsonate (Sonsonate, El Salvador) was founded in 1552.
  Fact 0.182: Santiago del Estero (Santiago del Estero, Argentina) was founded in 1553.
  Fact 0.183: Santiago del Estero is the oldest continuously inhabited European established settlement in Argentina.
  Fact 0.184: Sao Bernardo do Campo (Sao Paulo, Brazil) was founded in 1553.
  Fact 0.185: Embu (Sao Paulo, Brazil) was founded in 1554.
  Fact 0.186: Sao Paulo (Sao Paulo, Brazil) was founded in 1554.
  Fact 0.187: Sain Alto (Zacatecas, Mexico) was founded in 1555.
  Fact 0.188: Chalchihuites (Zacatecas, Mexico) was founded in 1556.
  Fact 0.189: Cuenca (Azuay, Ecuador) was founded in 1557 as Santa Ana de los Cuatro Rios de Cuenca.
  Fact 0.190: Santo Amaro (Bahia, Brazil) was founded in 1557.
  Fact 0.191: Merida (Merida, Venezuela) was founded in 1558.
  Fact 0.192: Londres (Catamarca, Argentina) was founded in 1558.
  Fact 0.193: Londres is the second oldest continuously inhabited European established settlement in Argentina.
  Fact 0.194: Londres was refounded and relocated several times.
  Fact 0.195: Mogi das Cruzes (Sao Paulo, Brazil) was founded in 1560.
  Fact 0.196: Ipojuca (Pernambuco, Brazil) was founded in 1560.
  Fact 0.197: Santa Cruz de la Sierra (Santa Cruz, Bolivia) was founded in 1561.
  Fact 0.198: Mendoza (Mendoza, Argentina) was founded in 1561.
  Fact 0.199: San Cristobal (Tachira, Venezuela) was founded in 1561.
  Fact 0.200: Itanhaem (Sao Paulo, Brasil) was founded in 1561.
  Fact 0.201: San Juan (San Juan, Argentina) was founded in 1562.
  Fact 0.202: Rio Grande (Zacatecas, Mexico) was founded in 1562.
  Fact 0.203: Susticacan (Zacatecas, Mexico) was founded in 1562.
  Fact 0.204: Cartago (Cartago, Costa Rica) was founded in 1563.
  Fact 0.205: Cartago is the oldest continuously inhabited European established settlement in Costa Rica.
  Fact 0.206: Sao Mateus (Espirito Santo, Brazil) was founded in 1564.
  Fact 0.207: Rio de Janeiro (Rio de Janeiro, Brazil) was founded in 1565.
  Fact 0.208: Saint Augustine (Florida, United States) was founded in 1565.
  Fact 0.209: Saint Augustine is the oldest continuously inhabited European established settlement in the continental United States.
  Fact 0.210: Saint Augustine was preceded by Puerto Rican colonies, Pensacola (Florida), which was destroyed in 1559, and Fort Caroline, which was destroyed in 1565.
  Fact 0.211: Tucuman (Tucuman, Argentina) was founded in 1565.
  Fact 0.212: Caracas (Capital District, Venezuela) was founded in 1567.
  Fact 0.213: Mazapil (Zacatecas, Mexico) was founded in 1568.
  Fact 0.214: Goiana (Pernambuco, Brazil) was founded in 1568.
  Fact 0.215: Goiana was declared a vila in 1685 and a cidade in 1840.
  Fact 0.216: Valaparaiso (Zacatecas, Mexico) was founded in 1568.
  Fact 0.217: Santa Ana (Santa Ana, El Salvador) was founded in 1569.
  Fact 0.218: Santa Ana was built over the Mayan city of Sihuatehuacan.
  Fact 0.219: Jerez (Zacatecas, Mexico) was founded in 1570.
  Fact 0.220: Sombrerete (Zacatecas, Mexico) was founded in 1570.
  Fact 0.221: Cochabamba (Cochabamba, Bolivia) was founded in 1571.
  Fact 0.222: Huancavelica (Huancavelica, Peru) was founded in 1572.
  Fact 0.223: San German (Puerto Rico, United States) was founded in 1573.
  Fact 0.224: San German is the second oldest European settlement in Puerto Rico.
  Fact 0.225: Cordoba (Cordoba, Argentina) was founded in 1573.
  Fact 0.226: Santa Fe (Santa Fe, Argentina) was founded in 1573.
  Fact 0.227: Buga (Valle del Cauca, Colombia) was founded in 1573.
  Fact 0.228: Huaraz (Ancash, Peru) was founded in 1574.
  Fact 0.229: Tarija (Tarija Department, Bolivia) was founded in 1574.
  Fact 0.230: Aguascalientes (Aguascalientes, Mexico) was founded in 1575.
  Fact 0.231: Leon (Guanajuato, Mexico) was founded in 1576.
  Fact 0.232: Juayua (Sonsonate, El Salvador) was founded in 1577.
  Fact 0.233: Fort-Liberte (Nord-Est, Haiti) was founded in 1578.
  Fact 0.234: Fort-Liberte was originally called Bayaha by the Spanish.
  Fact 0.235: Fort-Liberte is the oldest continuously inhabited European established settlement in Haiti.
  Fact 0.236: Tegucigalpa (Francisco Morazan, Honduras) was founded in 1578.
  Fact 0.237: Coamo (Puerto Rico, United States) was founded in 1579.
  Fact 0.238: Coamo is the third oldest European settlement in Puerto Rico.
  Fact 0.239: Coamo is in the same area where the Tainos had their village of Guayama.
  Fact 0.240: Coamo became officially a town in 1616.
  Fact 0.241: Coamo was given the title of villa by Spanish Royal Decree in 1778.
  Fact 0.242: Buenos Aires (Argentina) was founded in 1580.
  Fact 0.243: Santana de Parnaiba (Sao Paulo, Brasil) was founded in 1580.
  Fact 0.244: Santo Domingo (Xenacoj, Sacatepequez, Guatemala) was founded in 1580.
  Fact 0.245: Salta (Salta, Argentina) was founded in 1582.
  Fact 0.246: St John's (Newfoundland and Labrador, Canada) was founded in 1583.
  Fact 0.247: St John's is the oldest continuously inhabited British settlement in the Americas.
  Fact 0.248: Roanoke (North Carolina, United States) was founded in 1584.
  Fact 0.249: Joao Pessoa (Paraiba, Brazil) was founded in 1585.
  Fact 0.250: Concepcion del Oro (Zacatecas, Mexico) was founded in 1587.
  Fact 0.251: Corrientes (Corrientes, Argentina) was founded in 1588.
  Fact 0.252: Sao Cristovao (Sergipe, Brazil) was founded in 1590.
  Fact 0.253: Sao Cristovao was the first capital of Sergipe.
  Fact 0.254: Sao Cristovao was formerly known as Sergipe d'El Rei.
  Fact 0.255: Jimenez del Teul (Zacatecas, Mexico) was founded in 1591.
  Fact 0.256: Juan Aldama (Zacatecas, Mexico) was founded in 1591.
  Fact 0.257: Paudalho (Pernambuco, Brazil) was founded in 1591.
  Fact 0.258: La Rioja (La Rioja, Argentina) was founded in 1591.
  Fact 0.259: San Salvador de Jujuy (Jujuy, Argentina) was founded in 1593.
  Fact 0.260: Pinos (Zacatecas, Mexico) was founded in 1594.
  Fact 0.261: San Luis (San Luis, Argentina) was founded in 1594.
  Fact 0.262: Monterrey (Nuevo Leon, Mexico) was founded in 1596.
  Fact 0.263: Villahermosa (Tabasco, Mexico) was founded in 1596.
  Fact 0.264: Villahermosa was originally called Villa Felipe II.
  Fact 0.265: Portobelo (Colon, Panama) was founded in 1597.
  Fact 0.266: Parras (Coahuila, Mexico) was founded in 1598.
  Fact 0.267: Natal (Rio Grande do Norte, Brazil) was founded in 1599.
  Fact 0.268: Tadoussac (Quebec, Canada) was founded in 1599.
  Fact 0.269: Tadoussac is the oldest continuously inhabited French established settlement in the Americas.
  Fact 0.270: Tadoussac is the oldest European established settlement in Quebec.
  Fact 0.271: Facatativa (Cundinamarca, Colombia) was founded in 1600.
  Fact 0.272: Zipaquira (Cundinamarca, Colombia) was founded in 1600.
  Fact 0.273: David (Chiriqui Province, Panama) was founded in 1602.
  Fact 0.274: Salamanca (Guanajuato, Mexico) was founded in 1603.
  Fact 0.275: Port Royal (Nova Scotia, Canada) was founded in 1604.
  Fact 0.276: Port Royal is the oldest continuously inhabited European established settlement in Nova Scotia.
  Fact 0.277: Bayaguana (Monte Plata, Dominican Republic) was founded in 1606.
  Fact 0.278: Ibarra (Imbabura, Ecuador) was founded in 1606.
  Fact 0.279: Oruro (Oruro, Bolivia) was founded in 1606.
  Fact 0.280: Jamestown (Virginia, United States) was founded in 1607.
  Fact 0.281: Jamestown was the first permanent English established settlement in the Americas.
  Fact 0.282: Quebec City (Quebec, Canada) was founded in 1608.
  Fact 0.283: Fortaleza (Ceara, Brazil) was founded in 1609.
  Fact 0.284: Kecoughtan (Virginia, United States) was founded in 1610.
  Fact 0.285: Leon (Leon, Nicaragua) was originally founded in 1524 on the south-western shore of Lago Managua.
  Fact 0.286: Original Leon was destroyed by earthquakes.
  Fact 0.287: Leon was resettled 20 miles west in 1610 to its present-day location.
  Fact 0.288: Leon's original location is known as the ruins of Leon Viejo.
  Fact 0.289: Santa Fe (New Mexico, United States) was founded in 1610.
  Fact 0.290: Santa Fe is the oldest continuously inhabited state or territorial capital in the continental United States.
  Fact 0.291: Harbour Grace (Newfoundland and Labrador, Canada) was founded in 1610.
  Fact 0.292: Marechal Deodoro (Alagoas, Brazil) was founded in 1611.
  Fact 0.293: Sao Luis (Maranhao, Brazil) was founded in 1612.
  Fact 0.294: Sao Luis is the capital of Maranhao.
  Fact 0.295: St. George's (Bermuda) was founded in 1612.
  Fact 0.296: St. George's is the oldest continuously inhabited English established settlement in the Americas.
  Fact 0.297: Neiva (Huila, Colombia) was founded in 1612.
  Fact 0.298: Penedo (Alagoas, Brazil) was founded in 1613.
  Fact 0.299: Hopewell (Virginia, United States) was founded in 1613.
  Fact 0.300: Hopewell is the oldest continuously inhabited English settlement in North America.
  Fact 0.301: Hopewell was founded in 1613 as Bermuda City by Thomas Dale.
  Fact 0.302: Albany (New York, United States) was founded in 1614.
  Fact 0.303: Albany is the oldest US settlement north of Virginia.
  Fact 0.304: Albany is the second oldest state or territorial capital in the continental United States.
  Fact 0.305: Albany was incorporated in 1686.
  Fact 0.306: Sirinhaem (Pernambuco, Brazil) was founded in 1614.
  Fact 0.307: Sirinhaem was declared a vila in 1627 and a cidade in 1892.
  Fact 0.308: Cabo Frio (Rio de Janeiro, Brazil) was founded in 1615.
  Fact 0.309: Taos (New Mexico, United States) was founded in 1615.
  Fact 0.310: Ipiales (Narino, Colombia) was founded in 1615.
  Fact 0.311: Belem (Para, Brazil) was founded in 1616.
  Fact 0.312: Belem is the capital of Para.
  Fact 0.313: Medellin (Antioquia, Colombia) was founded in 1616 by Francisco de Herrera y Campuzano.
  Fact 0.314: Arecibo (Puerto Rico, United States) was founded in 1616.
  Fact 0.315: Jersey City (New Jersey, United States) was founded in 1617 as Pavonia, New Netherland.
  Fact 0.316: Cabo de Santo Agostinho (Pernambuco, Brazil) was founded in 1618.
  Fact 0.317: Cabo de Santo Agostinho was declared a vila in 1811 and a cidade in 1877.
  Fact 0.318: Ojocaliente (Zacatecas, Mexico) was founded in 1620.
  Fact 0.319: Plymouth (Massachusetts, United States) was founded in 1620.
  Fact 0.320: Bucaramanga (Santander, Colombia) was founded in 1622.
  Fact 0.321: Dover (New Hampshire, United States) was founded in 1623.
  Fact 0.322: Gloucester (Massachusetts, United States) was founded in 1623.
  Fact 0.323: Old Road (Saint Christopher, Saint Kitts and Nevis) was founded in 1624.
  Fact 0.324: Old Road is the oldest continuously inhabited British established settlement in the Caribbean.
  Fact 0.325: Old Road was the first successful non-Spanish established settlement in the Caribbean.
  Fact 0.326: Villa Soriano (Soriano, Uruguay) was founded in 1624.
  Fact 0.327: Villa Soriano is the oldest continuously inhabited European established settlement in Uruguay.
  Fact 0.328: New Amsterdam (New York, United States) was founded in 1625.
  Fact 0.329: New Amsterdam is now New York City.
  Fact 0.330: Quincy (Massachusetts, United States) was founded in 1625.
  Fact 0.331: Salem (Massachusetts, United States) was founded in 1626.
  Fact 0.332: Vitoria de Santo Antao (Pernambuco, Brazil) was founded in 1626.
  Fact 0.333: Vitoria de Santo Antao was declared a vila in 1811 and a cidade in 1843.
  Fact 0.334: Basseterre (Saint Christopher, Saint Kitts and Nevis) was founded in 1627.
  Fact 0.335: Basseterre is the oldest continuously inhabited French established settlement in the Caribbean.
  Fact 0.336: Bridgetown (Saint Michael, Barbados) was founded in 1628.
  Fact 0.337: Bridgetown is the second oldest continuously inhabited English established settlement in the Caribbean.
  Fact 0.338: Boston (Massachusetts, United States) was founded in 1630.
  Fact 0.339: Paramaribo (Paramaribo, Suriname) was founded in 1630.
  Fact 0.340: Paramaribo is the oldest continuously inhabited European established settlement in Suriname.
  Fact 0.341: Speightstown (Saint Peter, Barbados) was founded in 1630.
  Fact 0.342: Biddeford (Maine, United States) was founded in 1631.
  Fact 0.343: Hidalgo del Parral (Chihuahua, Mexico) was founded in 1631.
  Fact 0.344: Saint John (New Brunswick, Canada) was founded in 1631.
  Fact 0.345: Batopilas (Chihuahua, Mexico) was founded in 1632.
  Fact 0.346: Williamsburg (Virginia, United States) was founded in 1632.
  Fact 0.347: St. John's (Antigua and Barbuda) was founded in 1632.
  Fact 0.348: Green Bay (Wisconsin, United States) was founded in 1634.
  Fact 0.349: Green Bay is the oldest continuously inhabited French established settlement in the United States.
  Fact 0.350: St. Mary's City (Maryland, United States) was founded in 1634.
  Fact 0.351: Trois-Rivieres (Quebec, Canada) was founded in 1634.
  Fact 0.352: Willemstad (Curacao, Netherlands) was founded in 1634.
  Fact 0.353: Willemstad is the oldest continuously inhabited Dutch established settlement in the Caribbean.
  Fact 0.354: Concord (Massachusetts, United States) was founded in 1635.
  Fact 0.355: Old Saybrook (Connecticut, United States) was founded in 1635.
  Fact 0.356: Old Saybrook was originally a Dutch settlement called Kievits Hoek.
  Fact 0.357: Springfield (Massachusetts, United States) was founded in 1636.
  Fact 0.358: Providence (Rhode Island, United States) was founded in 1636.
  Fact 0.359: Hartford (Connecticut, United States) was founded in 1637.
  Fact 0.360: Belize City (Belize) was founded in 1638.
  Fact 0.361: Belize City is the oldest continuously inhabited European established settlement in Belize.
  Fact 0.362: Belize City was originally a Mayan city called Holzuz.
  Fact 0.363: Fort-de-France (Martinique) was founded in 1638.
  Fact 0.364: Fort-de-France was originally called Fort Saint Louis.
  Fact 0.365: New Haven (Connecticut, United States) was founded in 1638.
  Fact 0.366: Wilmington (Delaware, United States) was founded in 1638.
  Fact 0.367: Wilmington grew from Fort Christina, part of the New Sweden colony.
  Fact 0.368: Wilmington is the oldest continuously inhabited Swedish established settlement in the Americas.
  Fact 0.369: Cambridge (Massachusetts, United States) was founded in 1638.
  Fact 0.370: Rincon de Romos (Aguascalientes, Mexico) was founded in 1639.
  Fact 0.371: St. Marks (Florida, United States) was founded in 1639 or before.
  Fact 0.372: Barnstable (Massachusetts, United States) was founded in 1639.
  Fact 0.373: Barnstable is the second-oldest municipality in the United States and the only city on Cape Cod.
  Fact 0.374: Bridgeport (Connecticut, United States) was founded in 1639.
  Fact 0.375: Guilford (Connecticut, United States) was founded in 1639.
  Fact 0.376: Guilford is the location of the Henry Whitfield House.
  Fact 0.377: The Henry Whitfield House is the oldest house in Connecticut.
  Fact 0.378: The Henry Whitfield House is the oldest stone house in New England.
  Fact 0.379: Milford (Connecticut, United States) was founded in 1639.
  Fact 0.380: Newport (Rhode Island, United States) was founded in 1639.
  Fact 0.381: Tumaco (Narino, Colombia) was founded in 1640.
  Fact 0.382: Montreal (Quebec, Canada) was founded in 1642.
  Fact 0.383: Lexington (Massachusetts, United States) was founded in 1642.
  Fact 0.384: Warwick (Rhode Island, United States) was founded in 1642.
  Fact 0.385: Basse-Terre (Guadeloupe, France) was founded in 1643.
  Fact 0.386: Basse-Terre is the territorial capital.
  Fact 0.387: Dolores Hidalgo (Guanajuato, Mexico) was founded in 1643.
  Fact 0.388: Salvatierra (Guanajuato, Mexico) was founded in 1644.
  Fact 0.389: New London (Connecticut, United States) was founded in 1646.
  Fact 0.390: Alcantara (Maranhao, Brazil) was founded in 1648.
  Fact 0.391: Paranagua (Parana, Brazil) was founded in 1648.
  Fact 0.392: Annapolis (Maryland, United States) was founded in 1649.
  Fact 0.393: Castries (Castries, Saint Lucia) was founded in 1650.
  Fact 0.394: Saint George's (Saint George, Grenada) was founded in 1650.
  Fact 0.395: Norwalk (Connecticut, United States) was founded in 1651.
  Fact 0.396: Vieux Fort (Vieux Fort, Saint Lucia) was founded in 1654.
  Fact 0.397: Ciudad Juarez (Chihuahua, Mexico) was founded in 1659.
  Fact 0.398: El Paso (Texas, United States) was founded in 1659.
  Fact 0.399: Charlestown (Nevis, St Kitts & Nevis) was founded in 1660.
  Fact 0.400: Placentia (Newfoundland and Labrador, Canada) was founded in 1660.
  Fact 0.401: Placentia was the French capital until 1713.
  Fact 0.402: Placentia was originally called Plaisance.
  Fact 0.403: Rye (New York, United States) was founded in 1660.
  Fact 0.404: Cayenne (French Guiana, France) was founded in 1664.
  Fact 0.405: Cayenne is the oldest continuously inhabited European established settlement in French Guiana.
  Fact 0.406: Quibdo (Choco, Colombia) was founded in 1664.
  Fact 0.407: Port-de-Paix (Nord-Ouest, Haiti) was founded in 1665.
  Fact 0.408: Codrington (Barbuda, Antigua and Barbuda) was founded in 1666.
  Fact 0.409: Newark (New Jersey, United States) was founded in 1666.
  Fact 0.410: Paraty (Rio de Janeiro, Brazil) was founded in 1667.
  Fact 0.411: Sault Ste. Marie (Michigan, United States) was founded in 1668.
  Fact 0.412: Sault Ste. Marie is the oldest city in Michigan.
  Fact 0.413: Boqueirao (Paraiba, Brazil) was founded in 1670.
  Fact 0.414: Cap-Haitien (Nord, Haiti) was founded in 1670.
  Fact 0.415: Cap-Haitien was originally called Cap-Francais.
  Fact 0.416: Charleston (South Carolina, United States) was founded in 1670.
  Fact 0.417: Charlotte Amalie (St. Thomas, U.S. Virgin Islands, United States) was founded in 1672.
  Fact 0.418: Charlotte Amalie is the oldest permanent European settlement on Saint Thomas island.
  Fact 0.419: Charlotte Amalie is the oldest continuously inhabited Danish established settlement in the Americas.
  Fact 0.420: Kingston (Ontario, Canada) was founded in 1673.
  Fact 0.421: Kingston grew from Fort Frontenac.
  Fact 0.422: Kingston has been continuously inhabited since 1784.
  Fact 0.423: San Jose de Gracia (Aguascalientes, Mexico) was founded in 1673.
  Fact 0.424: Worcester (Massachusetts, United States) was founded in 1673.
  Fact 0.425: Cachoeira (Bahia, Brazil) was founded in 1674.
  Fact 0.426: Waterbury (Connecticut, United States) was founded in 1674.
  Fact 0.427: Crosswicks (New Jersey, United States) was founded in 1677.
  Fact 0.428: Crosswicks is a Quaker settlement.
  Fact 0.429: Crosswicks has been continuously inhabited since its founding.
  Fact 0.430: South Orange (New Jersey, United States) was founded in 1680.
  Fact 0.431: South Orange grew from Newark, later called Orange.
  Fact 0.432: Colonia del Sacramento (Colonia, Uruguay) was founded in 1680.
  Fact 0.433: Cockburn Town (Turks and Caicos Islands) was founded in 1681.
  Fact 0.434: Philadelphia (Pennsylvania, United States) was founded in 1681.
  Fact 0.435: Norfolk (Virginia, United States) was founded in 1682.
  Fact 0.436: Sao Borja (Rio Grande do Sul, Brazil) was founded in 1682.
  Fact 0.437: Dover (Delaware, United States) was founded in 1683.
  Fact 0.438: Escada (Pernambuco, Brazil) was founded in 1685.
  Fact 0.439: Trinidad (Beni Department, Bolivia) was founded in 1686.
  Fact 0.440: New Britain (Connecticut, United States) was founded in 1687.
  Fact 0.441: Sao Luiz Gonzaga (Rio Grande do Sul, Brazil) was founded in 1687.
  Fact 0.442: Sao Miguel das Missoes (Rio Grande do Sul, Brazil) was founded in 1687.
  Fact 0.443: Sao Nicolau (Rio Grande do Sul, Brazil) was founded in 1687.
  Fact 0.444: Marigot (Saint Martin) was founded in 1689.
  Fact 0.445: San Gil (Santander, Colombia) was founded in 1689.
  Fact 0.446: Port of Spain (Trinidad, Trinidad and Tobago) was founded in 1690.
  Fact 0.447: Sao Lourenco das Missoes (Rio Grande do Sul, Brazil) was founded in 1690.
  Fact 0.448: Santa Rosa de Viterbo (Boyaca, Colombia) was founded in 1690.
  Fact 0.449: Villanueva (Zacatecas, Mexico) was founded in 1692.
  Fact 0.450: Bom Jesus da Lapa (Bahia, Brazil) was founded in 1693.
  Fact 0.451: Burlington (New Jersey, United States) was founded in 1693.
  Fact 0.452: Curitiba (Parana, Brazil) was founded in 1693.
  Fact 0.453: Kingston (St Andrew, Jamaica) was founded in 1693.
  Fact 0.454: Nassau (New Providence, Bahamas) was founded in 1695.
  Fact 0.455: Saint-Marc (Artibonite, Haiti) was founded in 1695.
  Fact 0.456: Assu (Rio Grande do Norte, Brazil) was founded in 1696.
  Fact 0.457: Assu was declared a vila in 1766 and a cidade in 1845.
  Fact 0.458: Rimouski (Quebec, Canada) was founded in 1696.
  Fact 0.459: Ambato (Tungurahua, Ecuador) was founded in 1698.
  Fact 0.460: Pensacola (Florida, United States) was founded in 1698.
  Fact 0.461: Pensacola is known for being the first European settlement in North America.
  Fact 0.462: Biloxi (Mississippi, United States) was founded in 1699.
  Fact 0.463: Baton Rouge (Louisiana, United States) was founded in 1699.
  Fact 0.464: Barreiras (Bahia, Brazil) was founded in 1700.
  Fact 0.465: Detroit (Michigan, United States) was founded in 1701.
  Fact 0.466: Sao Joao del Rei (Minas Gerais, Brazil) was founded in 1701.
  Fact 0.467: Jesus Maria (Aguascalientes, Mexico) was founded in 1702.
  Fact 0.468: Mobile (Alabama, United States) was founded in 1702.
  Fact 0.469: Kaskaskia (Illinois, United States) was founded in 1703.
  Fact 0.470: Bath (North Carolina, United States) was founded in 1705.
  Fact 0.471: Albuquerque (New Mexico, United States) was founded in 1706.
  Fact 0.472: Santo Angelo (Rio Grande do Sul, Brazil) was founded in 1706.
  Fact 0.473: Chihuahua (Chihuahua, Mexico) was founded in 1709.
  Fact 0.474: Chatham (New Jersey, United States) was founded in 1710.
  Fact 0.475: Chatham was founded on land purchased in 1680.
  Fact 0.476: New Bern (North Carolina, United States) was founded in 1710.
  Fact 0.477: New Bern is the birthplace of Pepsi.
  Fact 0.478: Beaufort (South Carolina, United States) was founded in 1711.
  Fact 0.479: Ouro Preto (Minas Gerais, Brazil) was founded in 1711.
  Fact 0.480: Natchitoches (Louisiana, United States) was founded in 1714.
  Fact 0.481: Natchitoches is the oldest settlement in the Louisiana Purchase.
  Fact 0.482: Antonina (Parana, Brazil) was founded in 1714.
  Fact 0.483: Laguna (Santa Catarina, Brazil) was founded in 1714.
  Fact 0.484: Serro (Minas Gerais, Brazil) was founded in 1714.
  Fact 0.485: Kekionga (Indiana, United States) was founded in 1715 or before.
  Fact 0.486: Kekionga is the capital of the Miami tribe.
  Fact 0.487: Natchez (Mississippi, United States) was founded in 1716.
  Fact 0.488: Natchez dates to the founding of Fort Rosalie by the French.
  Fact 0.489: Brejo do Cruz (Paraiba, Brazil) was founded in 1717.
  Fact 0.490: Zacatecas (Zacatecas, Mexico) was founded in 1717.
  Fact 0.491: Westborough (Massachusetts, United States) was founded in 1717.
  Fact 0.492: Westborough was the one hundredth town in Massachusetts.
  Fact 0.493: New Orleans (Louisiana, United States) was founded in 1718.
  Fact 0.494: Rio de Contas (Bahia, Brazil) was founded in 1718.
  Fact 0.495: San Antonio (Texas, United States) was founded in 1718.
  Fact 0.496: Tiradentes (Minas Gerais, Brazil) was founded in 1718.
  Fact 0.497: Trenton (New Jersey, United States) was founded in 1719.
  Fact 0.498: Cortazar (Guanajuato, Mexico) was founded in 1721.
  Fact 0.499: Edenton (North Carolina, United States) was founded in 1722.
  Fact 0.500: Guaynabo (Puerto Rico, United States) was founded in 1723.
  Fact 0.501: Guaynabo was declared a pueblo in 1723 and a municipio in 1768.
  Fact 0.502: Brattleboro (Vermont, United States) was founded in 1724.
  Fact 0.503: Brattleboro grew out of Fort Dummer.
  Fact 0.504: Concord (New Hampshire, United States) was founded in 1725.
  Fact 0.505: Florianopolis (Santa Catarina, Brazil) was founded in 1726.
  Fact 0.506: Montevideo (Montevideo, Uruguay) was founded in 1726.
  Fact 0.507: Cuiaba (Mato Grosso, Brazil) was founded in 1727.
  Fact 0.508: Goias (Goias, Brazil) was founded in 1727.
  Fact 0.509: Pirenopolis (Goias, Brazil) was founded in 1727.
  Fact 0.510: Fredericksburg (Virginia, United States) was founded in 1728.
  Fact 0.511: Inhambupe (Bahia, Brazil) was founded in 1728.
  Fact 0.512: Nuuk (Greenland) was founded in 1728.
  Fact 0.513: Nuuk was originally a Norse colony called Godthab.
  Fact 0.514: Nuuk is the oldest continuously inhabited European established settlement in Greenland.
  Fact 0.515: Baltimore (Maryland, United States) was founded in 1729.
  Fact 0.516: Roseau (Saint George, Dominica) was founded in 1730.
  Fact 0.517: Fredericton (New Brunswick, Canada) was founded in 1732.
  Fact 0.518: Fredericton was originally called Ste. Anne's Point.
  Fact 0.519: Vincennes (Indiana, United States) was founded in 1732.
  Fact 0.520: Morretes (Parana, Brazil) was founded in 1733.
  Fact 0.521: Pau dos Ferros (Rio Grande do Norte, Brazil) was founded in 1733.
  Fact 0.522: Richmond (Virginia, United States) was founded in 1733.
  Fact 0.523: Savannah (Georgia, United States) was founded in 1733.
  Fact 0.524: Cucuta (Norte de Santander, Colombia) was founded in 1733.
  Fact 0.525: Augusta (Georgia, United States) was founded in 1736.
  Fact 0.526: Rio Grande (Rio Grande do Sul, Brazil) was founded in 1737.
  Fact 0.527: Fort Rouge (Manitoba, Canada) was founded in 1738.
  Fact 0.528: Fort Rouge is now Winnipeg, Manitoba.
  Fact 0.529: San Jose (San Jose, Costa Rica) was founded in 1738.
  Fact 0.530: Santa Rosalia de Camargo (Chihuahua, Mexico) was founded in 1740.
  Fact 0.531: Portalegre (Rio Grande do Norte, Brazil) was founded in 1740.
  Fact 0.532: San Felipe de Puerto Plata (Puerto Plata, Dominican Republic) was founded in 1740.
  Fact 0.533: Viamao (Rio Grande do Sul, Brazil) was founded in 1741.
  Fact 0.534: Canguaretama (Rio Grande do Norte, Brazil) was founded in 1743.
  Fact 0.535: Canguaretama was declared a vila in 1858 and a cidade in 1885.
  Fact 0.536: Caico (Rio Grande do Norte, Brazil) was founded in 1748.
  Fact 0.537: Caico was declared a vila in 1788 and a cidade in 1868.
  Fact 0.538: Alexandria (Virginia, United States) was founded in 1749.
  Fact 0.539: San Ignacio de Velasco (Santa Cruz Department, Bolivia) was founded in 1749.
  Fact 0.540: Port-au-Prince (Ouest, Haiti) was founded in 1749.
  Fact 0.541: Halifax (Nova Scotia, Canada) was founded in 1749.
  Fact 0.542: Windsor (Ontario, Canada) was founded in 1749.
  Fact 0.543: Windsor is the oldest continually inhabited settlement in Canada west of Montreal.
  Fact 0.544: Manchester (New Hampshire, United States) was founded in 1751.
  Fact 0.545: Manchester is a former American textile capital.
  Fact 0.546: Manchester is named after Manchester, England.
  Fact 0.547: Buique (Pernambuco, Brazil) was founded in 1752.
  Fact 0.548: Patos (Paraiba, Brazil) was founded in 1752.
  Fact 0.549: Patos was declared a vila in 1832 and a cidade in 1903.
  Fact 0.550: Tubac (Arizona, United States) was founded in 1752.
  Fact 0.551: Augusta (Maine, United States) was founded in 1754.
  Fact 0.552: Charlotte (North Carolina, United States) was founded in 1755.
  Fact 0.553: Salto (Salto, Uruguay) was founded in 1756.
  Fact 0.554: Santa Barbara de Samana (Samana, Dominican Republic) was founded in 1756.
  Fact 0.555: Yauco (Puerto Rico, United States) was founded in 1756.
  Fact 0.556: Estancia (Sergipe, Brazil) was founded in 1757.
  Fact 0.557: Pittsburgh (Pennsylvania, United States) was founded in 1758.
  Fact 0.558: Macapa (Amapa, Brazil) was founded in 1758.
  Fact 0.559: Ares (Rio Grande do Norte, Brazil) was founded in 1760.
  Fact 0.560: Sabana de la Mar (Hato Mayor, Dominican Republic) was founded in 1760.
  Fact 0.561: Sacaba (Cochabamba Department, Bolivia) was founded in 1761.
  Fact 0.562: Kingstown (St Vincent, Saint Vincent and the Grenadines) was founded in 1762.
  Fact 0.563: Parnaiba (Piaui, Brazil) was founded in 1762.
  Fact 0.564: Shepherdstown (West Virginia, United States) was founded in 1762.
  Fact 0.565: Shepherdstown was originally known as Mecklenburg.
  Fact 0.566: Allentown (Pennsylvania, United States) was founded in 1762.
  Fact 0.567: Allentown was incorporated as Northamptontown.
  Fact 0.568: Baia da Traicao (Paraiba, Brazil) was founded in 1762.
  Fact 0.569: Burlington (Vermont, United States) was founded in 1763.
  Fact 0.570: Panfilo Natera (Zacatecas, Mexico) was founded in 1763.
  Fact 0.571: Ellsworth (Maine, United States) was founded in 1763.
  Fact 0.572: Philipsburg (Sint Maarten, Netherlands) was founded in 1763.
  Fact 0.573: St. Louis (Missouri, United States) was founded in 1763.
  Fact 0.574: Charlottetown (Prince Edward Island, Canada) was founded in 1764.
  Fact 0.575: Pointe-a-Pitre (Grand Terre, Guadeloupe) was founded in 1764.
  Fact 0.576: Port Elizabeth (Grenadines, Saint Vincent and the Grenadines) was founded in 1765.
  Fact 0.577: Portsmouth (Saint John, Dominica) was founded in 1765.
  Fact 0.578: Ceara-Mirim (Rio Grande do Norte, Brazil) was founded in 1767.
  Fact 0.579: Araioses (Maranhao, Brazil) was founded in 1767.
  Fact 0.580: Elizabethton (Tennessee, United States) was founded in 1769.
  Fact 0.581: Falmouth (Trelawny, Jamaica) was founded in 1769.
  Fact 0.582: San Diego (California, United States) was founded in 1769.
  Fact 0.583: San Diego grew from the Presidio of San Diego.
  Fact 0.584: Lapa (Parana, Brazil) was founded in 1769.
  Fact 0.585: Monterey (California, United States) was founded in 1770.
  Fact 0.586: Monterey grew from the Presidio of Monterey.
  Fact 0.587: Monterey was the original capital of California.
  Fact 0.588: Araxa (Minas Gerais, Brazil) was founded in 1770.
  Fact 0.589: Calvillo (Aguascalientes, Mexico) was founded in 1771.
  Fact 0.590: Porto Alegre (Rio Grande do Sul, Brazil) was founded in 1772.
  Fact 0.591: Tucson (Arizona, United States) was founded in 1775.
  Fact 0.592: Castro (Parana, Brazil) was founded in 1774.
  Fact 0.593: Lexington (Kentucky, United States) was founded in 1775.
  Fact 0.594: Boonesborough (Kentucky, United States) was founded in 1775.
  Fact 0.595: Boonesborough grew from Fort Boonesborough, built by pioneer Daniel Boone.
  Fact 0.596: Sao Lourenco da Mata (Pernambuco, Brazil) was founded in 1775.
  Fact 0.597: Sao Lourenco da Mata had district status in 1775, village status in 1884, and municipality status in 1890.
  Fact 0.598: San Francisco (California, United States) was founded in 1776.
  Fact 0.599: Sincelejo (Sucre, Colombia) was founded in 1776.
  Fact 0.600: San Jose (California, United States) was founded in 1777.
  Fact 0.601: San Jose was originally known as El Pueblo de San Jose de Guadalupe.
  Fact 0.602: San Jose was the first town in the Spanish colony of Nueva California, which later became Alta California.
  Fact 0.603: Monteria (Cordoba, Colombia) was founded in 1777.
  Fact 0.604: Corumba (Mato Grosso do Sul, Brazil) was founded in 1778.
  Fact 0.605: Louisville (Kentucky, United States) was founded in 1778.
  Fact 0.606: Louisville grew from Fort Nelson, established by explorer George Rogers Clark.
  Fact 0.607: San Francisco de Macoris (Duarte, Dominican Republic) was founded in 1778.
  Fact 0.608: Jonesborough (Tennessee, United States) was founded in 1779.
  Fact 0.609: Jonesborough was later organized as the lost State of Franklin, with Jonesborough as capital, in 1784.
  Fact 0.610: Nashville (Tennessee, United States) was founded in 1779.
  Fact 0.611: Nashville grew from Fort Nashborough.
  Fact 0.612: Codo (Maranhao, Brazil) was founded in 1780.
  Fact 0.613: Codo was declared a vila in 1833 and a cidade in 1896.
  Fact 0.614: Las Matas de Farfan (San Juan, Dominican Republic) was founded in 1780.
  Fact 0.615: Arauca (Arauca, Colombia) was founded in 1780.
  Fact 0.616: Montpelier (Vermont, United States) was founded in 1781.
  Fact 0.617: Los Angeles (California, United States) was founded in 1781.
  Fact 0.618: Catu (Bahia, Brazil) was founded in 1782.
  Fact 0.619: Georgetown (Demerara-Mahaica, Guyana) was founded in 1782.
  Fact 0.620: Georgetown was originally called La Nouvelle Ville.
  Fact 0.621: Vitoria da Conquista (Bahia, Brazil) was founded in 1783.
  Fact 0.622: San Fernando (Trinidad, Trinidad and Tobago) was founded in 1784.
  Fact 0.623: Harrisburg (Pennsylvania, United States) was founded in 1785.
  Fact 0.624: North Battleford (Saskatchewan, Canada) was founded in 1785 as a fur trading post.
  Fact 0.625: Battleford was the capital of the North West Territories in 1877.
  Fact 0.626: North Battleford was incorporated as a city with a population of 5000 or more in 1913.
  Fact 0.627: Asheville (North Carolina, United States) was founded in 1785.
  Fact 0.628: Gustavia (Saint Barthelemy) was founded in 1785.
  Fact 0.629: Huntington (West Virginia, United States) was founded in 1785.
  Fact 0.630: Sydney (Nova Scotia, Canada) was founded in 1785.
  Fact 0.631: Columbia (South Carolina, United States) was founded in 1786.
  Fact 0.632: Escada (Pernambuco, Brazil) was declared a vila in 1854 and a cidade in 1873.
  Fact 0.633: Florissant (Missouri, United States) was founded in 1786.
  Fact 0.634: Florissant was originally known as St. Ferdinand.
  Fact 0.635: Frankfort (Kentucky, United States) was founded in 1786.
  Fact 0.636: Portland (Maine, United States) was founded in 1786.
  Fact 0.637: Boa Ventura (Paraiba, Brazil) was founded in 1787.
  Fact 0.638: Marietta (Ohio, United States) was founded in 1788.
  Fact 0.639: Cincinnati (Ohio, United States) was founded in 1788.
  Fact 0.640: Charleston (West Virginia, United States) was founded in 1788.
  Fact 0.641: Charleston grew from Fort Lee.
  Fact 0.642: Mercedes (Soriano, Uruguay) was founded in 1788.
  Fact 0.643: Buffalo (New York, United States) was founded in 1789.
  Fact 0.644: Itambe (Pernambuco, Brazil) was founded in 1789.
  Fact 0.645: Itambe was declared a vila in 1867 and a cidade in 1879.
  Fact 0.646: Hamilton (Bermuda) was founded in 1790.
  Fact 0.647: Washington (District of Columbia, United States) was founded in 1790.
  Fact 0.648: Jacksonville (Florida, United States) was founded in 1791.
  Fact 0.649: Jacksonville was known as Cowford.
  Fact 0.650: Knoxville (Tennessee, United States) was founded in 1791.
  Fact 0.651: Bangor (Maine, United States) was founded in 1791.
  Fact 0.652: Raleigh (North Carolina, United States) was founded in 1792.
  Fact 0.653: Sherbrooke (Quebec, Canada) was founded in 1793.
  Fact 0.654: Toronto (Ontario, Canada) was founded in 1793.
  Fact 0.655: Fort Wayne (Indiana, United States) was founded in 1794.
  Fact 0.656: Edmonton (Alberta, Canada) was founded in 1795.
  Fact 0.657: Edmonton grew from Fort Edmonton.
  Fact 0.658: Erie (Pennsylvania, United States) was founded in 1795.
  Fact 0.659: Erie grew from the French Fort Presque Isle.
  Fact 0.660: Maryville (Tennessee, United States) was founded in 1795.
  Fact 0.661: Maryville grew from the American Fort Craig.
  Fact 0.662: Cleveland (Ohio, United States) was founded in 1796.
  Fact 0.663: Oranjestad (Aruba, Netherlands) was founded in 1796.
  Fact 0.664: Chaguanas (Trinidad, Trinidad and Tobago) was founded in 1797.
  Fact 0.665: Franklinton (Ohio, United States) was founded in 1797.
  Fact 0.666: Franklinton was eventually absorbed by Columbus, Ohio.
  Fact 0.667: Araruama (Rio de Janeiro, Brazil) was founded in 1799.
  Fact 0.668: Hull (Quebec, Canada) was founded in 1800.
  Fact 0.669: Hull was formerly known as Wrightville.
  Fact 0.670: Sonson (Antioquia, Colombia) was founded in 1800.
  Fact 0.671: Chapadinha (Maranhao, Brazil) was founded in 1802.
  Fact 0.672: Santa Cruz de Barahona (Barahona, Dominican Republic) was founded in 1802.
  Fact 0.673: Chicago (Illinois, United States) was founded in 1803.
  Fact 0.674: Chicago grew from Fort Dearborn.
  Fact 0.675: Huntsville (Alabama, United States) was founded in 1805.
  Fact 0.676: Hot Springs (Arkansas, United States) was founded in 1807.
  Fact 0.677: Agua Preta (Pernambuco, Brazil) was founded in 1809.
  Fact 0.678: Agua Preta was declared a vila in 1846 and a cidade in 1895.
  Fact 0.679: Guarapuava (Parana, Brazil) was founded in 1810.
  Fact 0.680: Manchester (New Hampshire, United States) was founded in 1810.
  Fact 0.681: Pilao Arcado (Bahia, Brazil) was founded in 1810.
  Fact 0.682: San Bernardino (California, United States) was founded in 1810.
  Fact 0.683: Garanhuns (Pernambuco, Brazil) was founded in 1811.
  Fact 0.684: Astoria (Oregon, United States) was founded in 1811.
  Fact 0.685: Columbus (Ohio, United States) was founded in 1812.
  Fact 0.686: Pelotas (Rio Grande do Sul, Brazil) was founded in 1812.
  Fact 0.687: Pelotas was declared a vila in 1832 and a cidade in 1835.
  Fact 0.688: Capela (Sergipe, Brazil) was founded in 1813.
  Fact 0.689: Chisec (Alta Verapaz, Guatemala) was founded in 1813.
  Fact 0.690: Barranquilla (Atlantico, Colombia) was founded in 1813.
  Fact 0.691: Areia (Paraiba, Brazil) was founded in 1815.
  Fact 0.692: Hamilton (Ontario, Canada) was founded in 1815.
  Fact 0.693: Alagoinhas (Bahia, Brazil) was founded in 1816.
  Fact 0.694: Chattanooga (Tennessee, United States) was founded in 1816.
  Fact 0.695: Chattanooga was originally named Ross's Landing.
  Fact 0.696: Saginaw (Michigan, United States) was founded in 1816.
  Fact 0.697: Savaneta (Aruba, Netherlands) was founded in 1816.
  Fact 0.698: Fort Smith (Arkansas, United States) was founded in 1817.
  Fact 0.699: Itaguai (Rio de Janeiro, Brazil) was founded in 1818.
  Fact 0.700: Montgomery (Alabama, United States) was founded in 1819.
  Fact 0.701: Montgomery is near the site of the earlier French Fort Toulouse.
  Fact 0.702: Springfield (Illinois, United States) was founded in 1819.
  Fact 0.703: Managua (Managua, Nicaragua) was founded in 1819.
  Fact 0.704: Memphis (Tennessee, United States) was founded in 1819.
  Fact 0.705: Memphis is near the site of the earlier French Fort Prudhomme.
  Fact 0.706: Palmeira (Parana, Brazil) was founded in 1819.
  Fact 0.707: Tuscaloosa (Alabama, United States) was founded in 1819.
  Fact 0.708: Tuscaloosa is a former state capital.
  Fact 0.709: Tuscaloosa grew from former Native American settlements beginning in 1580.
  Fact 0.710: Cotegipe (Bahia, Brazil) was founded in 1820.
  Fact 0.711: Little Rock (Arkansas, United States) was founded in 1821.
  Fact 0.712: Indianapolis (Indiana, United States) was founded in 1821.
  Fact 0.713: Jefferson City (Missouri, United States) was founded in 1821.
  Fact 0.714: Decatur (Alabama, United States) was founded in 1821.
  Fact 0.715: Ponta Grossa (Parana, Brazil) was founded in 1822.
  Fact 0.716: Jackson (Mississippi, United States) was founded in 1822.
  Fact 0.717: Tampa (Florida, United States) was founded in 1823.
  Fact 0.718: Tampa grew from the earlier military post Fort Brooke.
  Fact 0.719: Vancouver (Washington, United States) was founded in 1824.
  Fact 0.720: Tallahassee (Florida, United States) was founded in 1824.
  Fact 0.721: Vicksburg (Mississippi, United States) was founded in 1825.
  Fact 0.722: Grand Rapids (Michigan, United States) was founded in 1825.
  Fact 0.723: Syracuse (New York, United States) was founded in 1825 as a village.
  Fact 0.724: Syracuse received a city charter in 1847.
  Fact 0.725: Ipiranga (Parana, Brazil) was founded in 1826.
  Fact 0.726: London (Ontario, Canada) was founded in 1826.
  Fact 0.727: Bytown (Ontario, Canada) was founded in 1826.
  Fact 0.728: Bytown is now Ottawa, Ontario.
  Fact 0.729: Fort Leavenworth (Kansas, United States) was founded in 1827.
  Fact 0.730: St. Andrews (Florida, United States) was founded in 1827.
  Fact 0.731: St. Andrews is now part of Panama City.
  Fact 0.732: Key West (Florida, United States) was founded in 1828.
  Fact 0.733: Greenville (South Carolina, United States) was founded in 1831.
  Fact 0.734: Piracanjuba (Goias, Brazil) was founded in 1831.
  Fact 0.735: Goianinha (Rio Grande do Norte, Brazil) was founded in 1832.
  Fact 0.736: Touros (Rio Grande do Norte, Brazil) was founded in 1832.
  Fact 0.737: Bananeiras (Paraiba, Brazil) was founded in 1833.
  Fact 0.738: Juazeiro (Bahia, Brazil) was founded in 1833.
  Fact 0.739: Kitchener (Ontario, Canada) was founded in 1833.
  Fact 0.740: Kitchener was originally called Berlin.
  Fact 0.741: Milwaukee (Wisconsin, United States) was founded in 1833.
  Fact 0.742: Nazare da Mata (Pernambuco, Brazil) was founded in 1833.
  Fact 0.743: Nazare da Mata was declared a vila in 1833 and a cidade in 1850.
  Fact 0.744: Rio Formoso (Pernambuco, Brazil) was founded in 1833.
  Fact 0.745: Rio Formoso was declared a vila in 1833 and a cidade in 1850.
  Fact 0.746: Vassouras (Rio de Janeiro, Brazil) was founded in 1833.
  Fact 0.747: Austin (Texas, United States) was founded in 1835.
  Fact 0.748: Barra do Corda (Maranhao, Brazil) was founded in 1835.
  Fact 0.749: Curupuru (Maranhao, Brazil) was founded in 1835.
  Fact 0.750: Curupuru was declared a vila in 1841 and a cidade in 1920.
  Fact 0.751: Davenport (Iowa, United States) was founded in 1836.
  Fact 0.752: Oshawa (Ontario, Canada) was founded in 1836.
  Fact 0.753: Shreveport (Louisiana, United States) was founded in 1836.
  Fact 0.754: Madison (Wisconsin, United States) was founded in 1836.
  Fact 0.755: Tulsa (Oklahoma, United States) was founded in 1836.
  Fact 0.756: The Lochapoka named their new settlement Tulasi, meaning old town.
  Fact 0.757: Gloria do Goita (Pernambuco, Brazil) was founded in 1837.
  Fact 0.758: Gloria do Goita was declared a vila in 1877 and a cidade in 1884.
  Fact 0.759: Lansing (Michigan, United States) was founded in 1837.
  Fact 0.760: Houston (Texas, United States) was founded in 1837.
  Fact 0.761: Divina Pastora (Sergipe, Brazil) was founded in 1838.
  Fact 0.762: Kansas City (Missouri, United States) was founded in 1838.
  Fact 0.763: St Paul (Minnesota, United States) was founded in 1838.
  Fact 0.764: Santa Rita (Paraiba, Brazil) was founded in 1839.
  Fact 0.765: Santa Rita was declared a vila in 1890 and a cidade in 1924.
  Fact 0.766: Summerside (Prince Edward Island, Canada) was founded in 1840.
  Fact 0.767: Villavicencio (Meta, Colombia) was founded in 1840.
  Fact 0.768: Cedar Rapids (Iowa, United States) was founded in 1841.
  Fact 0.769: Dallas (Texas, United States) was founded in 1841.
  Fact 0.770: Piata (Bahia, Brazil) was founded in 1842.
  Fact 0.771: Salem (Oregon, United States) was founded in 1842.
  Fact 0.772: Atlanta (Georgia, United States) was founded in 1843.
  Fact 0.773: Atlanta was originally known as Terminus, later renamed Marthasville.
  Fact 0.774: Atlanta acquired the name Atlanta in 1847.
  Fact 0.775: Des Moines (Iowa, United States) was founded in 1843.
  Fact 0.776: Stanley (East Falkland, Falkland Islands) was founded in 1843.
  Fact 0.777: Uruguaiana (Rio Grande do Sul, Brazil) was founded in 1843.
  Fact 0.778: Uruguaiana was declared a vila in 1846 and a cidade in 1874.
  Fact 0.779: Victoria (British Columbia, Canada) was founded in 1843.
  Fact 0.780: Lencois (Bahia, Brazil) was founded in 1844.
  Fact 0.781: Araruna (Paraiba, Brazil) was founded in 1845.
  Fact 0.782: Portland (Oregon, United States) was founded in 1845.
  Fact 0.783: Alagoa Grande (Paraiba, Brazil) was founded in 1847.
  Fact 0.784: Alagoa Grande was declared a vila in 1865 and a cidade in 1908.
  Fact 0.785: Salt Lake City (Utah, United States) was founded in 1847.
  Fact 0.786: Salt Lake City was originally known as Great Salt Lake City.
  Fact 0.787: Caruaru (Pernambuco, Brazil) was founded in 1848.
  Fact 0.788: Caruaru was the first municipality in the Agreste region of Pernambuco state.
  Fact 0.789: Rio Verde (Goias, Brazil) was founded in 1848.
  Fact 0.790: Sacramento (California, United States) was founded in 1848.
  Fact 0.791: Provo (Utah, United States) was founded in 1849.
  Fact 0.792: Manizales (Caldas, Colombia) was founded in 1849.
  Fact 0.793: San Luis (Colorado, United States) was founded in 1851.
  Fact 0.794: Seattle (Washington, United States) was founded in 1851.
  Fact 0.795: Jerico (Antioquia, Colombia) was founded in 1851.
  Fact 0.796: Mossoro (Rio Grande do Norte, Brazil) was founded in 1852.
  Fact 0.797: Sao Jose dos Pinhais (Parana, Brazil) was founded in 1852.
  Fact 0.798: Colon (Colon, Panama) was founded in 1852.
  Fact 0.799: Olympia (Washington, United States) was founded in 1853.
  Fact 0.800: Omaha (Nebraska, United States) was founded in 1854.
  Fact 0.801: Anajatuba (Maranhao, Brazil) was founded in 1854.
  Fact 0.802: Topeka (Kansas, United States) was founded in 1854.
  Fact 0.803: Aracaju (Sergipe, Brazil) was founded in 1855.
  Fact 0.804: Lincoln (Nebraska, United States) was founded in 1856.
  Fact 0.805: Lincoln was originally called Lancaster.
  Fact 0.806: O'Fallon (Missouri, United States) was founded in 1856.
  Fact 0.807: Sioux Falls (South Dakota, United States) was founded in 1856.
  Fact 0.808: Boquim (Sergipe, Brazil) was founded in 1857.
  Fact 0.809: Carson City (Nevada, United States) was founded in 1858.
  Fact 0.810: Denver (Colorado, United States) was founded in 1858.
  Fact 0.811: Yankton (South Dakota, United States) was founded in 1859.
  Fact 0.812: Chico (California, United States) was founded in 1860.
  Fact 0.813: Boise (Idaho, United States) was founded in 1863.
  Fact 0.814: Wichita (Kansas, United States) was founded in 1863.
  Fact 0.815: Casper (Wyoming, United States) was founded in 1864.
  Fact 0.816: Casper was originally called Platte Bridge Station.
  Fact 0.817: Helena (Montana, United States) was founded in 1864.
  Fact 0.818: Salinas (California, United States) was founded in 1864.
  Fact 0.819: Prince Albert (Saskatchewan, Canada) was founded in 1866.
  Fact 0.820: Prince Albert was settled by Rev. James Nisbet.
  Fact 0.821: Prince Albert was incorporated as a city with a population of 5000 or more on October 8, 1904.
  Fact 0.822: Cheyenne (Wyoming, United States) was founded in 1867.
  Fact 0.823: Gameleira (Pernambuco, Brazil) was founded in 1867.
  Fact 0.824: Minneapolis (Minnesota, United States) was founded in 1867.
  Fact 0.825: Colinas (Maranhao, Brazil) was founded in 1868.
  Fact 0.826: Colinas was declared a vila in 1870 and a cidade in 1891.
  Fact 0.827: Phoenix (Arizona, United States) was founded in 1868.
  Fact 0.828: Afogados da Ingazeira (Pernambuco, Brazil) was founded in 1870.
  Fact 0.829: Campo Largo (Parana, Brazil) was founded in 1870.
  Fact 0.830: Puerto Limon (Limon, Costa Rica) was founded in 1870.
  Fact 0.831: Aguas Belas (Pernambuco, Brazil) was founded in 1871.
  Fact 0.832: Alto Parnaiba (Maranhao, Brazil) was founded in 1871.
  Fact 0.833: Birmingham (Alabama, United States) was founded in 1871.
  Fact 0.834: Colorado Springs (Colorado, United States) was founded in 1871.
  Fact 0.835: Fargo (North Dakota, United States) was founded in 1871.
  Fact 0.836: Imbituva (Parana, Brazil) was founded in 1871.
  Fact 0.837: Sao Joao do Triunfo (Parana, Brazil) was founded in 1871.
  Fact 0.838: Anniston (Alabama, United States) was founded in 1872.
  Fact 0.839: Bismarck (North Dakota, United States) was founded in 1872.
  Fact 0.840: Tibagi (Parana, Brazil) was founded in 1872.
  Fact 0.841: Jaboatao dos Guararapes (Pernambuco, Brazil) was founded in 1873.
  Fact 0.842: Jaboatao dos Guararapes had its first settlement in 1593, village status in 1873, and city status in 1884.
  Fact 0.843: Timbauba (Pernambuco, Brazil) was founded in 1873.
  Fact 0.844: Timbauba was declared a vila in 1879 and a cidade in 1884.
  Fact 0.845: Orlando (Florida, United States) was founded in 1875.
  Fact 0.846: Calgary (Alberta, Canada) was founded in 1875.
  Fact 0.847: Calgary grew from Fort Calgary.
  Fact 0.848: Humboldt (Saskatchewan, Canada) was founded in 1875.
  Fact 0.849: Humboldt was incorporated as a city with a population of 5000 or more on November 7, 2000.
  Fact 0.850: Boa Vista (Paraiba, Brazil) was founded in 1876.
  Fact 0.851: Cajapio (Maranhao, Brazil) was founded in 1876.
  Fact 0.852: Rapid City (South Dakota, United States) was founded in 1876.
  Fact 0.853: Billings (Montana, United States) was founded in 1877.
  Fact 0.854: Jaquimeyes (Barahona, Dominican Republic) was founded in 1877.
  Fact 0.855: Coeur d'Alene (Idaho, United States) was founded in 1878.
  Fact 0.856: Colombo (Parana, Brazil) was founded in 1878.
  Fact 0.857: Vicencia (Pernambuco, Brazil) was founded in 1879.
  Fact 0.858: Vicencia was declared a vila in 1891 and a cidade in 1928.
  Fact 0.859: Pierre (South Dakota, United States) was founded in 1880.
  Fact 0.860: Juneau (Alaska, United States) was founded in 1881.
  Fact 0.861: Moose Jaw (Saskatchewan, Canada) was founded in 1881.
  Fact 0.862: Moose Jaw was incorporated as a city with a population of 5000 or more in November 1903.
  Fact 0.863: Brandon (Manitoba, Canada) was founded in 1882.
  Fact 0.864: Mao (Valverde, Dominican Republic) was founded in 1882.
  Fact 0.865: Restauracion (Dajabon, Dominican Republic) was founded in 1882.
  Fact 0.866: Yorkton (Saskatchewan, Canada) was founded in 1882.
  Fact 0.867: Yorkton was settled by the York Farmers' Colonization Company Limited on May 12, 1882.
  Fact 0.868: Yorkton was incorporated as a city with a population of 5000 or more on February 1, 1928.
  Fact 0.869: Swift Current (Saskatchewan, Canada) was founded in 1882.
  Fact 0.870: The Canadian Pacific Railway arrived at Swift Current on December 10, 1882.
  Fact 0.871: Swift Current was incorporated as a city with a population of 5000 or more on January 15, 1914.
  Fact 0.872: Regina (Saskatchewan, Canada) was founded in 1882.
  Fact 0.873: Regina was first named Pile O' Bones and then renamed Regina.
  Fact 0.874: Regina is the capital city of Saskatchewan.
  Fact 0.875: Regina was incorporated as a city with a population of 5000 or more on June 19, 1903.
  Fact 0.876: Rio Branco (Acre, Brazil) was founded in 1882.
  Fact 0.877: Saskatoon (Saskatchewan, Canada) was founded in 1883.
  Fact 0.878: Saskatoon began as the Temperance Colony founded at Nutana.
  Fact 0.879: Riversdale, Nutana, and Saskatoon were incorporated as a city with a population of 5000 or more in 1906.
  Fact 0.880: Melfort (Saskatchewan, Canada) was founded in 1884.
  Fact 0.881: Melfort's Stoney Creek settlement began in 1884.
  Fact 0.882: Melfort was incorporated as a city with a population of 5000 or more on July 1, 1907.
  Fact 0.883: Vancouver (British Columbia, Canada) was founded in 1886.
  Fact 0.884: Gulfport (Mississippi, United States) was founded in 1887.
  Fact 0.885: Virginia Beach (Virginia, United States) was founded in 1888.
  Fact 0.886: Virginia Beach grew from the Seatack community.
  Fact 0.887: Oklahoma City (Oklahoma, United States) was founded in 1889.
  Fact 0.888: Whiting (Indiana, United States) was founded in 1889.
  Fact 0.889: Ijui (Rio Grande do Sul, Brazil) was founded in 1890.
  Fact 0.890: Aliança (Pernambuco, Brazil) was founded in 1892.
  Fact 0.891: Alianca was declared a vila in 1909 and a cidade in 1928.
  Fact 0.892: Catende (Pernambuco, Brazil) was founded in 1892 as a district of Palmares.
  Fact 0.893: Catende became an autonomous municipality in 1909.
  Fact 0.894: Estevan (Saskatchewan, Canada) was founded in 1892.
  Fact 0.895: The CPR arrived in Estevan in 1893.
  Fact 0.896: Estevan was incorporated as a city with a population of 5000 or more on March 1, 1957.
  Fact 0.897: Guayaramerin (Beni, Bolivia) was founded in 1892.
  Fact 0.898: Restauracion (Dajabon, Dominican Republic) was founded in 1892.
  Fact 0.899: Vernon (British Columbia, Canada) was founded in 1892.
  Fact 0.900: Araripina (Pernambuco, Brazil) was founded in 1893 as a district of Ouricuri.
  Fact 0.901: Araripina became an autonomous municipality in 1928.
  Fact 0.902: Catuipe (Rio Grande do Sul, Brazil) was founded in 1893.
  Fact 0.903: Riberalta (Beni, Bolivia) was founded in 1894.
  Fact 0.904: Traverse City (Michigan, United States) was founded in 1895.
  Fact 0.905: Condado (Pernambuco, Brazil) was founded in 1896.
  Fact 0.906: Condado was declared a cidade in 1958.
  Fact 0.907: Inhumas (Goias, Brazil) was founded in 1896.
  Fact 0.908: Miami (Florida, United States) was founded in 1896.
  Fact 0.909: Santa Catalina la Tinta (Alta Verapaz, Guatemala) was founded in 1896.
  Fact 0.910: Jequie (Bahia, Brazil) was founded in 1897.
  Fact 0.911: Nelson (British Columbia, Canada) was founded in 1897.
  Fact 0.912: Weyburn (Saskatchewan, Canada) was founded in 1898.
  Fact 0.913: Weyburn began as the Signal Hill settlement.
  Fact 0.914: Weyburn was incorporated as a city in 1913.
  Fact 0.915: Chetumal (Quintana Roo, Mexico) was founded in 1898.
  Fact 0.916: Chetumal was originally called Payo Obispo.
  Fact 0.917: Porto Acre (Acre, Brazil) was founded in 1899.
  Fact 0.918: Afranio (Pernambuco, Brazil) was founded in 1900 as a district of Petrolina.
  Fact 0.919: Afranio became an autonomous municipality in 1963.
  Fact 0.920: Fairbanks (Alaska, United States) was founded in 1901.
  Fact 0.921: Florencia (Caqueta, Colombia) was founded in 1902.
  Fact 0.922: Lloydminster (Saskatchewan, Canada) was founded in 1903.
  Fact 0.923: Lloydminster was a Brittania colony settled by Rev. Exton Lloyd and Rev. Isaac Barr.
  Fact 0.924: Lloydminster was incorporated as a city with a population of 5000 or more in 1958.
  Fact 0.925: Cruzeiro do Sul (Acre, Brazil) was founded in 1904.
  Fact 0.926: Grytviken (South Georgia) was founded in 1904.
  Fact 0.927: Sena Madureira (Acre, Brazil) was founded in 1904.
  Fact 0.928: Xapuri (Acre, Brazil) was founded in 1904.
  Fact 0.929: Cobija (Pando, Bolivia) was founded in 1906.
  Fact 0.930: Feijo (Acre, Brazil) was founded in 1906.
  Fact 0.931: Melville (Saskatchewan, Canada) was founded in 1907.
  Fact 0.932: Melville was incorporated as a city with a population of 5000 or more on August 1, 1960.
  Fact 0.933: Tarauaca (Acre, Brazil) was founded in 1907.
  Fact 0.934: Sao Mateus do Sul (Parana, Brazil) was founded in 1908.
  Fact 0.935: Estreito (Maranhao, Brazil) was founded in 1909.
  Fact 0.936: Brasileia (Acre, Brazil) was founded in 1910.
  Fact 0.937: Kindersley (Saskatchewan, Canada) was founded in 1910.
  Fact 0.938: Porto Walter (Acre, Brazil) was founded in 1910.
  Fact 0.939: Villazon (Potosi, Bolivia) was founded in 1910.
  Fact 0.940: Las Vegas (Nevada, United States) was founded in 1911.
  Fact 0.941: Anchorage (Alaska, United States) was founded in 1914.
  Fact 0.942: Yopal (Casanare, Colombia) was founded in 1915.
  Fact 0.943: Leticia (Amazonas, Colombia) was founded in 1928.
  Fact 0.944: Pabellon de Arteaga (Aguascalientes, Mexico) was founded in 1929.
  Fact 0.945: Puerto Carreno (Vichada, Colombia) was founded in 1930.
  Fact 0.946: Loreto (Zacatecas, Mexico) was founded in 1931.
  Fact 0.947: Yellowknife (Northwest Territories, Canada) was founded in 1935.
  Fact 0.948: Mitu (Vaupes, Colombia) was founded in 1935.
  Fact 0.949: San Jose del Guaviare (Guaviare, Colombia) was founded in 1938.
  Fact 0.950: Iqaluit (Nunavut, Canada) was founded in 1942.
  Fact 0.951: Iqaluit was originally called Frobisher Bay.
  Fact 0.952: Freeport (Grand Bahama, Bahamas) was founded in 1955.
  Fact 0.953: Ciudad del Este (Alto Parana, Paraguay) was founded in 1957.
  Fact 0.954: Ciudad del Este was originally called Puerto Flor de Lis.
  Fact 0.955: Rankin Inlet (Nunavut, Canada) was founded in 1957.
  Fact 0.956: Brasilia (Distrito Federal, Brazil) was founded in 1960.
  Fact 0.957: Brasilia was created in 1960 as the national capital.
  Fact 0.958: Belmopan (Cayo, Belize) was founded in 1970.
  Fact 0.959: Linden (Upper Demerara-Berbice, Guyana) was founded in 1970.
  Fact 0.960: Linden was formed by combining the towns of Christianburg, MacKenzie, and Wismar.
  Fact 0.961: Cancun (Quintana Roo, Mexico) was founded in 1970.
  Fact 0.962: Inirida is in Guainia, Colombia.
  Fact 0.963: Palmas (Tocantins, Brazil) was founded 1 year after the creation of the State of Tocantins.
  Fact 0.964: Palmas is the newest and smallest Brazilian capital city.

Retrieved items:
<item 1>
List of cities in the Americas by year of foundation
1564 São Mateus Espírito Santo Brazil 1565 Rio de Janeiro Rio de Janeiro Brazil 1565 Saint Augustine Florida United States Oldest continuously inhabited
European established settlement in the continental United States . Preceded by Puerto Rican colonies , Pensacola , Florida , which was destroyed in 1559 , and
Fort Caroline , destroyed in 1565 . 1565 Tucumán Tucumán Argentina 1567 Caracas Capital District Venezuela 1568 Mazapil Zacatecas Mexico 1568 Goiana Pernambuco
Brazil Declared vila in 1685 ; cidade in 1840 . 1568 Valaparaíso Zacatecas Mexico 1569 Santa Ana Santa Ana El Salvador Built over Mayan city of Sihuatehuacán .
</item 1>

<item 2>
List of cities in the Americas by year of foundation
1000 Acoma Pueblo and Taos Pueblo New Mexico United States 1050 Motul Yucatán Mexico 1050 Pachuca Hidalgo Mexico 1100 Cusco Cusco Province Peru 1100 Oraibi
Arizona United States ( Hopi Reservation ) ( 2 ) 1168 Ecatepec Estado de Mexico Mexico 1259 Chimaulhuacan Mexico State Mexico 1313 Xalapa Veracruz Mexico 1325
Tenochtitlan Mexico City Mexico Largest pre-Columbian city in the Americas , later called Mexico City . 1450 Zuni Pueblo New Mexico United States ( 3 ) 1470
Iximche Chimaltenango Guatemala 1492 La Navidad Nord - Est Haiti First European settlement in the New World during the Age of Discovery . 1493 La Isabela Puerto
Plata Dominican Republic 1498 Santo Domingo Distrito Nacional Dominican Republic Capital of the Dominican Republic . Oldest continuously inhabited European
established settlement in the Americas . Founded in 1498 , by Bartholomew Columbus .
</item 2>

<item 3>
List of cities in the Americas by year of foundation
Marks Florida United States ( 11 ) 1639 Barnstable Massachusetts United States Second - oldest municipality and only city on Cape Cod 1639 Bridgeport
Connecticut United States 1639 Guilford Connecticut United States Location of the Henry Whitfield House , the oldest house in Connecticut and the oldest stone
house in New England 1639 Milford Connecticut United States 1639 Newport Rhode Island United States 1640 Tumaco Nariño Colombia 1642 Montreal Quebec Canada 1642
Lexington Massachusetts United States ( 12 ) 1642 Warwick Rhode Island United States 1643 Basse - Terre Guadeloupe France Territorial capital .
</item 3>

<item 4>
List of cities in the Americas by year of foundation
1710 New Bern North Carolina United States Birthplace of Pepsi 1711 Beaufort South Carolina United States 1711 Ouro Preto Minas Gerais Brazil 1714 Natchitoches
Louisiana United States Oldest settlement in the Louisiana Purchase 1714 Antonina Paraná Brazil 1714 Laguna Santa Catarina Brazil 1714 Serro Minas Gerais Brazil
1715 ( prior to ) Kekionga Indiana United States Capital of the Miami tribe . 1716 Natchez Mississippi United States Dates to the founding of Fort Rosalie by
the French.
</item 4>

<item 5>
List of cities in the Americas by year of foundation
States 1693 Curitiba Paraná Brazil 1693 Kingston St Andrew Jamaica 1695 Nassau New Providence Bahamas 1695 Saint - Marc Artibonite Haiti 1696 Assú Rio Grande do
Norte Brazil Declared vila in 1766 ; cidade in 1845 . 1696 Rimouski Quebec Canada 1698 Ambato Tungurahua Ecuador 1698 Pensacola Florida United States Known for
being the first European settlement in North America . 1699 Biloxi Mississippi United States 1699 Baton Rouge Louisiana United States 1700 Barreiras Bahia
Brazil 1701 Detroit Michigan United States 1701 São João del Rei Minas Gerais Brazil 1702 Jesús María Aguascalientes Mexico 1702 Mobile Alabama United States
1703 Kaskaskia Illinois United States 1705 Bath North Carolina United States 1706 Albuquerque New Mexico United States 1706 Santo Ângelo Rio Grande do Sul
Brazil 1709 Chihuahua Chihuahua Mexico 1710 Chatham New Jersey United States On land purchased in 1680 .
</item 5>

<item 6>
List of cities in the Americas by year of foundation
1664 Quibdó Chocó Colombia 1665 Port - de-Paix Nord - Ouest Haiti 1666 Codrington Barbuda Antigua and Barbuda 1666 Newark New Jersey United States 1667 Paraty
Rio de Janeiro Brazil 1668 Sault Ste . Marie Michigan United States ( 13 ) , oldest city in Michigan . 1670 Boqueirão Paraíba Brazil 1670 Cap - Haïtien Nord
Haiti Originally called `` Cap - Français '' 1670 Charleston South Carolina United States 1672 Charlotte Amalie , St. Thomas U.S. Virgin Islands United States
Oldest permanent European settlement in Saint Thomas island . Oldest continuously inhabited Danish established settlement in the Americas . 1673 Kingston
Ontario Canada Grew from Fort Frontenac . Continuously inhabited since 1784 . 1673 San José de Gracia Aguascalientes Mexico 1673 Worcester Massachusetts United
States 1674 Cachoeira Bahia Brazil 1674 Waterbury Connecticut United States 1677 Crosswicks New Jersey United States Quaker settlement . Continuously inhabited
since founding .
</item 6>

<item 7>
List of cities in the Americas by year of foundation
1643 Dolores Hidalgo Guanajuato Mexico 1644 Salvatierra Guanajuato Mexico 1646 New London Connecticut United States 1648 Alcântara Maranhão Brazil 1648
Paranaguá Paraná Brazil 1649 Annapolis Maryland United States 1650 Castries Castries Saint Lucia 1650 Saint George 's Saint George Grenada 1651 Norwalk
Connecticut United States 1654 Vieux Fort Vieux Fort Saint Lucia 1659 Ciudad Juárez Chihuahua Mexico 1659 El Paso Texas United States 1660 Charlestown Nevis St
Kitts & Nevis 1660 Placentia Newfoundland and Labrador Canada French Capital until 1713 , originally called Plaisance 1660 Rye New York United States 1664
Cayenne French Guiana France Oldest continuously inhabited European established settlement in French Guiana .
</item 7>

<item 8>
List of cities in the Americas by year of foundation
1616 Medellín Antioquia Colombia Founded by Francisco de Herrera y Campuzano 1616 Arecibo Puerto Rico United States 1617 Jersey City , New Jersey New Jersey
United States Pavonia , New Netherland 1618 Cabo de Santo Agostinho Pernambuco Brazil Declared vila in 1811 ; cidade in 1877 . 1620 Ojocaliente Zacatecas Mexico
1620 Plymouth Massachusetts United States 1622 Bucaramanga Santander Colombia 1623 Dover New Hampshire United States 1623 Gloucester Massachusetts United States
1624 Old Road Saint Christopher Saint Kitts and Nevis Oldest continuously inhabited British established settlement in the Caribbean , First successful '
non-Spanish ' established settlement in the Caribbean . 1624 Villa Soriano Soriano Uruguay Oldest continuously inhabited European established settlement in
Uruguay . 1625 New Amsterdam New York United States Now New York City . 1625 Quincy Massachusetts United States 1626 Salem Massachusetts United States 1626
Vitória de Santo Antão Pernambuco Brazil Declared vila in 1811 ; cidade in 1843 .
</item 8>

<item 9>
List of cities in the Americas by year of foundation
Founded in 1498 , by Bartholomew Columbus . 1502 Santa Cruz del Seibo El Seibo Dominican Republic 1504 Azua de Compostela Azua Dominican Republic 1504 Santiago
de los Caballeros Santiago Dominican Republic 1505 Cotuí Sánchez Ramírez Dominican Republic 1506 Salvaleón de Higüey La Altagracia Dominican Republic 1508 Bonao
Monseñor Nouel Dominican Republic 1508 Caparra Puerto Rico United States First city founded by Europeans , although not continuously inhabited , in the United
States . Abandoned in 1521 with the removal of the capital to San Juan . 1510 Santa Maria la Antigua del Darien Urabá Colombia First city founded by Europeans
on the continent of South America . 1510 Nombre de Dios Colon Panama Oldest continuously inhabited European established settlement in Panama . 1511 Baracoa
Guantánamo Cuba Oldest continuously inhabited European established settlement in Cuba , former capital of Cuba .
</item 9>

<item 10>
List of cities in the Americas by year of foundation
George 's Bermuda Oldest continuously inhabited English established settlement in the Americas . 1612 Neiva Huila Colombia 1613 Penedo Alagoas Brazil 1613
Hopewell Virginia United States Oldest continuously inhabited English settlement in North America . Founded in 1613 as Bermuda City by Thomas Dale . 1614 Albany
, New York New York United States Oldest US settlement north of Virginia and second oldest state or territorial capital in the continental United States ,
incorporated 1686 1614 Sirinhaém Pernambuco Brazil Declared vila in 1627 ; cidade in 1892 . 1615 Cabo Frio Rio de Janeiro Brazil 1615 Taos New Mexico United
States 1615 Ipiales Nariño Colombia 1616 Belém Pará Brazil Capital of Pará .
</item 10>

<item 11>
List of cities in the Americas by year of foundation
1724 Brattleboro Vermont United States Grew out of Fort Dummer . 1725 Concord New Hampshire United States 1726 Florianópolis Santa Catarina Brazil 1726
Montevideo Montevideo Uruguay 1727 Cuiabá Mato Grosso Brazil 1727 Goiás Goiás Brazil 1727 Pirenópolis Goiás Brazil 1728 Fredericksburg Virginia United States
1728 Inhambupe Bahia Brazil 1728 Nuuk Greenland Norse colony was originally called Godthab . Oldest continuously inhabited European established settlement in
Greenland . 1729 Baltimore Maryland United States 1730 Roseau Saint George Dominica 1732 Fredericton New Brunswick Canada Originally called Ste . Anne 's Point
.
</item 11>

<item 12>
List of cities in the Americas by year of foundation
Year City State , province , dept. , etc . Country Notes 7500 BC Tlapacoya Ixtapaluca Mexico 4000 BC Puerto Hormiga Culture Cartagena Colombia 3710 BC Aspero
Norte Chico Peru 2627 BC Caral Norte Chico Peru 1500 BC Kaminaljuyu Guatemala city Guatemala 800 BC Cuicuilco Mexico City Mexico 700 BC Ticul Yucatán Mexico 500
BC Cholula Puebla Mexico 300 BC Teotihuacan México Mexico In the Valley of Mexico 200 Mitla Oaxaca Mexico 200 Acanceh Yucatan Mexico 500 Cuenca Azuay Ecuador
524 Ejutla Oaxaca Mexico ( 1 ) 550 Izamal Yucatan Mexico 600 Cahokia Illinois United States 713 Tula Hidalgo Mexico 1001 L'Anse aux Meadows Newfoundland and
Labrador Canada Oldest known European ( Norse ) settlement in the Americas . Possibly founded by Leif Erikson , as part of Vinland , in 1001 AD .
</item 12>

<item 13>
List of cities in the Americas by year of foundation
( 14 ) 1717 Brejo do Cruz Paraíba Brazil 1717 Zacatecas Zacatecas Mexico 1717 Westborough Massachusetts United States One Hundredth Town in Massachusetts 1718
New Orleans Louisiana United States 1718 Rio de Contas Bahia Brazil 1718 San Antonio Texas United States 1718 Tiradentes Minas Gerais Brazil 1719 Trenton New
Jersey United States 1721 Cortazar Guanajuato Mexico 1722 Edenton North Carolina United States 1723 Guaynabo Puerto Rico United States Declared pueblo in 1723 ;
municipio in 1768 . 1724 Brattleboro Vermont United States Grew out of Fort Dummer .
</item 13>

<item 14>
List of cities in the Americas by year of foundation
1810 Guarapuava Paraná Brazil 1810 Manchester New Hampshire United States 1810 Pilão Arcado Bahia Brazil 1810 San Bernardino California United States 1811
Garanhuns Pernambuco Brazil 1811 Astoria Oregon United States 1812 Columbus Ohio United States 1812 Pelotas Rio Grande do Sul Brazil Declared vila in 1832 ;
cidade in 1835 . 1813 Capela Sergipe Brazil 1813 Chisec Alta Verapaz Guatemala 1813 Barranquilla Atlántico Colombia 1815 Areia Paraíba Brazil 1815 Hamilton
Ontario Canada 1816 Alagoinhas Bahia Brazil 1816 Chattanooga Tennessee United States Originally named Ross 's Landing . 1816 Saginaw Michigan United States 1816
Savaneta Aruba Netherlands 1817 Fort Smith Arkansas United States 1818 Itaguaí Rio de Janeiro Brazil 1819 Montgomery Alabama United States Near the site of the
earlier French Fort Toulouse . 1819 Springfield Illinois United States 1819 Managua Managua Nicaragua 1819 Memphis Tennessee United States Near the site of the
earlier French Fort Prudhomme .
</item 14>

<item 15>
List of cities in the Americas by year of foundation
Continuously inhabited since founding . 1680 South Orange New Jersey United States Grew from Newark ( later Orange ) . 1680 Colonia del Sacramento Colonia
Uruguay 1681 Cockburn Town Turks and Caicos Islands 1681 Philadelphia Pennsylvania United States 1682 Norfolk Virginia United States 1682 São Borja Rio Grande
do Sul Brazil 1683 Dover Delaware United States 1685 Escada Pernambuco Brazil 1686 Trinidad Beni Department Bolivia 1687 New Britain Connecticut United States
1687 São Luiz Gonzaga Rio Grande do Sul Brazil 1687 São Miguel das Missões Rio Grande do Sul Brazil 1687 São Nicolau Rio Grande do Sul Brazil 1689 Marigot Saint
Martin 1689 San Gil Santander Colombia 1690 Port of Spain Trinidad Trinidad and Tobago 1690 São Lourenço das Missões Rio Grande do Sul Brazil 1690 Santa Rosa de
Viterbo Boyacá Colombia 1692 Villanueva Zacatecas Mexico 1693 Bom Jesus da Lapa Bahia Brazil 1693 Burlington New Jersey United States 1693 Curitiba Paraná
Brazil 1693 Kingston St Andrew Jamaica 1695
</item 15>

<item 16>
List of cities in the Americas by year of foundation
1636 Springfield Massachusetts United States 1636 Providence Rhode Island United States 1637 Hartford Connecticut United States ( 9 ) 1638 Belize City Belize
Belize Oldest continuously inhabited European established settlement in Belize . Original Mayan city called Holzuz . 1638 Fort - de-France Martinique Originally
called Fort Saint Louis . 1638 New Haven Connecticut United States ( 10 ) 1638 Wilmington Delaware United States Grew from Fort Christina , part of the New
Sweden colony . Oldest continuously inhabited Swedish established settlement in the Americas . 1638 Cambridge Massachusetts United States 1639 Rincón de Romos
Aguascalientes Mexico 1639 ( prior to ) St.
</item 16>

<item 17>
List of cities in the Americas by year of foundation
Formerly known as Sergipe d'El Rei 1591 Jiménez del Teul Zacatecas Mexico 1591 Juan Aldama Zacatecas Mexico 1591 Paudalho Pernambuco Brazil 1591 La Rioja La
Rioja Argentina 1593 San Salvador de Jujuy Jujuy Argentina 1594 Pinos Zacatecas Mexico 1594 San Luis San Luis Argentina 1596 Monterrey Nuevo León Mexico 1596
Villahermosa Tabasco Mexico Originally called Villa Felipe II . 1597 Portobelo Colón Panama 1598 Parras Coahuila Mexico 1599 Natal Rio Grande do Norte Brazil
1599 Tadoussac Quebec Canada Oldest continuously inhabited French established settlement in the Americas , oldest European established settlement in Quebec .
1600 Facatativá Cundinamarca Colombia 1600 Zipaquirá Cundinamarca Colombia 1602 David Chiriquí Province Panama 1603 Salamanca Guanajuato Mexico 1604 Port Royal
Nova Scotia Canada Oldest continuously inhabited European established settlement in Nova Scotia .
</item 17>

<item 18>
List of cities in the Americas by year of foundation
1606 Bayaguana Monte Plata Dominican Republic 1606 Ibarra Imbabura Ecuador 1606 Oruro Oruro Bolivia 1607 Jamestown Virginia United States First permanent
English established settlement in the Americas . 1608 Quebec City Quebec Canada 1609 Fortaleza Ceará Brazil 1610 Kecoughtan Virginia United States 1524 León
León Nicaragua Original location ( now known as the ruins of Leon Viejo ) on the south - western shore of Lago Managua founded in 1524 , but destroyed by
earthquakes , and resettled 20 miles west , in 1610 , to its present - day location at Leon . 1610 Santa Fe New Mexico United States Oldest continuously
inhabited state or territorial capital in the continental United States . ( 8 ) 1610 Harbour Grace Newfoundland and Labrador Canada 1611 Marechal Deodoro ,
Alagoas Alagoas Brazil 1612 São Luís Maranhão Brazil Capital of Maranhão . 1612 St. George 's Bermuda Oldest continuously inhabited English established
settlement in the Americas .
</item 18>

<item 19>
List of cities in the Americas by year of foundation
Louis Missouri United States 1764 Charlottetown Prince Edward Island Canada 1764 Pointe - à - Pitre Grand Terre Guadeloupe 1765 Port Elizabeth Grenadines Saint
Vincent and the Grenadines 1765 Portsmouth Saint John Dominica 1767 Ceará - Mirim Rio Grande do Norte Brazil 1767 Araioses Maranhão Brazil 1769 Elizabethton
Tennessee United States 1769 Falmouth Trelawny Jamaica 1769 San Diego California United States Grew from Presidio of San Diego 1769 Lapa Paraná Brazil 1770
Monterey California United States Grew from Presidio of Monterey . Original capital of California ( 16 ) 1770 Araxá Minas Gerais Brazil 1771 Calvillo
Aguascalientes Mexico 1772 Porto Alegre Rio Grande do Sul Brazil 1775 Tucson Arizona United States 1774 Castro Paraná Brazil 1775 Lexington Kentucky United
States 1775 Boonesborough Kentucky United States Grew from Fort Boonesborough , built by pioneer Daniel Boone .
</item 19>

<item 20>
List of cities in the Americas by year of foundation
1786 Florissant Missouri United States Originally known as St. Ferdinand . 1786 Frankfort Kentucky United States 1786 Portland Maine United States 1787 Boa
Ventura Paraíba Brazil 1788 Marietta Ohio United States 1788 Cincinnati Ohio United States 1788 Charleston West Virginia United States Grew from Fort Lee . ( 17
) 1788 Mercedes Soriano Uruguay 1789 Buffalo New York United States 1789 Itambé Pernambuco Brazil Declared vila in 1867 ; cidade in 1879 . 1790 Hamilton Bermuda
1790 Washington District of Columbia United States 1791 Jacksonville Florida United States Known as `` Cowford '' . 1791 Knoxville Tennessee United States 1791
Bangor Maine United States 1792 Raleigh North Carolina United States 1793 Sherbrooke Quebec Canada 1793 Toronto Ontario Canada 1794 Fort Wayne Indiana United
States 1795 Edmonton Alberta Canada Grew from Fort Edmonton . 1795 Erie Pennsylvania United States Grew from the French Fort Presque Isle . 1795 Maryville
Tennessee United States Grew from the American Fort Craig .
</item 20>
=== END ITEM id=c676121a85f9a41e ===
