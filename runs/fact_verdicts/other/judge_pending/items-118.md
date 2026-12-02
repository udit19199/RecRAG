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

=== ITEM id=8a8b8679d5bfe18d ===
Gold sentences and facts:
Sentence 0: Nigeria is the largest oil and gas producer in Africa . Crude oil from the delta basin comes in two types : light , and comparatively heavy -- the lighter around 36 gravity and the heavier , 20 -- 25 gravity . Both types are paraffinic and low in sulfur .
  Fact 0.0: Nigeria is the largest oil and gas producer in Africa.
  Fact 0.1: Crude oil from the delta basin comes in two types: light, and comparatively heavy.
  Fact 0.2: The lighter type has a gravity of around 36.
  Fact 0.3: The heavier type has a gravity of 20 to 25.
  Fact 0.4: Both types of crude oil from the delta basin are paraffinic.
  Fact 0.5: Both types of crude oil from the delta basin are low in sulfur.

Retrieved items:
<item 1>
Petroleum industry in Nigeria
Petroleum industry in Nigeria - wikipedia Petroleum industry in Nigeria Jump to : navigation , search Nigeria is the largest oil and gas producer in Africa .
Crude oil from the delta basin comes in two types : light , and comparatively heavy -- the lighter around 36 gravity and the heavier , 20 -- 25 gravity . Both
types are paraffinic and low in sulfur . The gates of the oil refinery in Port Harcourt Contents ( hide ) 1 History of oil exploration 2 Production and
exploration 2.1 Offshore 2.2 Natural gas 2.3 Downstream 3 Current manufacturing 4 History and politics 4.1 Colonial legacy ( 1800s -- 1960s ) 4.2 Implications
and causes of civil war ( 1966 -- 1970 ) 4.3 Industry nationalisation ( 1970 -- 1979 ) 4.4 Attempted democracy and debt ( 1979 -- 1983 ) 4.5 Return to military
rule and electoral annulment ( 1983 -- 1993 ) 4.6 An environment of crisis ( 1993 -- present ) 5 Operating agreements 5.
</item 1>

<item 2>
Petroleum industry in Nigeria
Though Nigeria is a major oil exporter , it imports most of its gasoline , and when fuel subsidies were lifted in January 2012 , fuel increased from roughly
$1.70 per gallon to $3.50 . Nigeria produces a form of oil ideal for the United States , has huge reserves , and has increased its production to 2.8 million
barrels ( 450,000 m ) of oil a day . But this , some say , is all a resource curse that is hurting Nigeria and disadvantaging her people . Oil theft ( edit ) A
report analysing the effect of oil theft in Nigeria revealed in July 2013 that Nigeria lost $10.9 billion in potential oil revenues between 2009 and 2011 .
Environmental impact ( edit ) See also : Environmental issues in Nigeria Map of vegetation in Nigeria The Niger Delta comprises 70,000 square kilometres (
27,000 square miles ) of wetlands formed primarily by sediment deposition . Home to more than 20 million people and 40 different ethnic groups , this floodplain
makes up 7.5 % of Nigeria 's total land mass . It is the largest wetland and maintains the third - largest drainage area in Africa .
</item 2>

<item 3>
Petroleum industry in Nigeria
An open - air market for illegal crude oil operates off the Niger Delta , called the Togo Triangle . Natural gas ( edit ) Natural gas reserves are well over
5,300 km ( 187 × 10 ^ cu ft ) , the gas reserves are three times as substantial as the crude oil reserves . The biggest natural gas initiative is the Nigerian
Liquified Natural Gas Company , which is operated jointly by several companies and the state . It began exploration and production in 1999 . Chevron is also
attempting to create the Escravos Gas Utilization project which will be capable of producing 4,500,000 m ( 160 × 10 ^ cu ft ) per day . gas reserves . In 2008 ,
the government prepared a Gas Master Plan that was intended to promote natural gas production and encourage the supply of natural gas to domestic power stations
so as to help alleviate the country 's electricity shortages . There is also an export gas pipeline , known as the West African Gas Pipeline , in the works but
has encountered numerous setbacks . The pipeline would allow for transportation of natural gas to Benin , Ghana , Togo , and Cote d'Ivoire .
</item 3>

<item 4>
Sub-Saharan Africa
Petringa , Maria : Brazza , A Life for Africa . Bloomington , Indiana : AuthorHouse , 2006 . ISBN 978 - 1 - 4259 - 1198 - 0 Wm . Roger Louis and Jean Stengers :
E.D. Morel 's History of the Congo Reform Movement , Clarendon Press Oxford , 1968 . External links ( edit ) African People Website 50 Factoids about
Sub-Saharan Africa The Story of Africa -- BBC World Service ( hide ) Regions of the world Regions of Africa Central Africa Guinea region Gulf of Guinea Cape
Lopez Mayombe Igboland Mbaise Maputaland Pool Malebo Congo Basin Chad Basin Congolese rainforests Ouaddaï highlands Ennedi Plateau East Africa African Great
Lakes Albertine Rift East African Rift Great Rift Valley Gregory Rift Rift Valley lakes Swahili coast Virunga Mountains Zanj Horn of Africa Afar Triangle Al -
Habash Barbara Danakil Alps Danakil Desert Ethiopian Highlands Gulf of Aden Gulf of Tadjoura Indian Ocean islands Comoros Islands North Africa Maghreb Barbary
Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile Darfur
</item 4>

<item 5>
Sahara
Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba Mountains Nubia The
Sudans Upper Egypt Western Sahara West Africa Pepper Coast Gold Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin
Guinean Forests of West Africa Niger Delta Inner Niger Delta Southern Africa Madagascar Central Highlands ( Madagascar ) Northern Highlands Rhodesia North South
Thembuland Succulent Karoo Nama Karoo Bushveld Highveld Fynbos Cape Floristic Region Kalahari Desert Okavango Delta False Bay Hydra Bay Macro-regions Aethiopia
Arab world Commonwealth realm East African montane forests Eastern Desert Equatorial Africa Françafrique Gibraltar Arc Greater Middle East Islands of Africa
List of countries where Arabic is an official language Mediterranean Basin MENA MENASA Middle East Mittelafrika Negroland Northeast Africa Portuguese - speaking
African countries Sahara Sahel Sub-Saharan Africa Sudan ( region ) Sudanian Savanna Tibesti Mountains Tropical Africa Coordinates : 23 ° N 13 ° E ﻿ / ﻿ 23 ° N
13 ° E ﻿ / 23 ;
</item 5>

<item 6>
Petroleum industry in Nigeria
The most productive region of the nation is the coastal Niger Delta Basin in the Niger Delta or `` South - south '' region which encompasses 78 of the 159 oil
fields . Most of Nigeria 's oil fields are small and scattered , and as of 1990 , these small unproductive fields accounted for 62.1 % of all Nigerian
production . This contrasts with the sixteen largest fields which produced 37.9 % of Nigeria 's petroleum at that time . As a result of the numerous small
fields , an extensive and well - developed pipeline network has been engineered to transport the crude oil . Also because of the lack of highly productive
fields , money from the jointly operated ( with the federal government ) companies is constantly directed towards petroleum exploration and production . Nigeria
's petroleum is classified mostly as `` light '' and `` sweet '' , as the oil is largely free of sulphur . Nigeria is the largest producer of sweet oil in OPEC
. This sweet oil is similar in composition to petroleum extracted from the North Sea . This crude oil is known as `` Bonny light '' .
</item 6>

<item 7>
Sub-Saharan Africa
Transportation cost is low and no pipelines have to be laid as in Central Asia . Almost all reserves are offshore , so political turmoil within the host country
will not directly interfere with operations . Sub-Saharan oil is viscous , with a very low sulfur content . This quickens the refining process and effectively
reduces costs . New sources of oil are being located in Sub-Saharan Africa more frequently than anywhere else . Of all new sources of oil , 1⁄3 are in
Sub-Saharan Africa . Agriculture ( edit ) Agricultural fields in Rwanda 's Eastern Province Sub-Saharan Africa has more variety of grains than anywhere in the
world . Between 13,000 and 11,000 BCE wild grains began to be collected as a source of food in the cataract region of the Nile , south of Egypt . The collecting
of wild grains as source of food spread to Syria , parts of Turkey , and Iran by the eleventh millennium BCE . By the tenth and ninth millennia southwest Asians
domesticated their wild grains , wheat , and barley after the notion of collecting wild grains spread from the Nile . Numerous crops have been domesticated in
the region and spread to other parts of the world .
</item 7>

<item 8>
Sub-Saharan Africa
According to the World Bank , the economic growth rate in the region had risen to 4.7 % in 2013 , with a rate of 5.2 % forecasted for 2014 . This continued rise
was attributed to increasing investment in infrastructure and resources as well as steady expenditure per household . Energy and power ( edit ) Main article :
Mineral industry of Africa Oil production by country ( with other key actors of African or oil economy ) Rank Area bb / day Year Like ... _ W : World 85540000
2007 est . 01 E : Russia 9980000 2007 est . 02 Ar : Saudi Arb 9200000 2008 est . 04 As : Libya 4725000 2008 est . Iran 10 Af : Nigeria / Africa 2352000 2011 est
. Norway 15 Af : Algeria 2173000 2007 est . 16 Af : Angola 1910000 2008 est . 17 Af : Egypt 1845000 2007 est . 27 Af : Tunisia 664000 2007 est . Australia 31 Af
: Sudan 466100 2007 est .
</item 8>

<item 9>
Sub-Saharan Africa
Barbary Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba
Mountains Nubia The Sudans Upper Egypt Western Sahara West Africa Pepper Coast Gold Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf
of Guinea Niger Basin Guinean Forests of West Africa Niger Delta Inner Niger Delta Southern Africa Madagascar Central Highlands ( Madagascar ) Northern
Highlands Rhodesia North South Thembuland Succulent Karoo Nama Karoo Bushveld Highveld Fynbos Cape Floristic Region Kalahari Desert Okavango Delta False Bay
Hydra Bay Macro-regions Aethiopia Arab world Commonwealth realm East African montane forests Eastern Desert Equatorial Africa Françafrique Gibraltar Arc Greater
Middle East Islands of Africa List of countries where Arabic is an official language Mediterranean Basin MENA MENASA Middle East Mittelafrika Negroland
Northeast Africa Portuguese - speaking African countries Sahara Sahel Sub-Saharan Africa Sudan ( region ) Sudanian Savanna Tibesti Mountains Tropical Africa
Regions of Asia Central Greater Middle East Aral Sea Aralkum Desert Caspian Sea Dead Sea Sea of Galilee Transoxiana Turan Greater Khorasan
</item 9>

<item 10>
Sahara
The desert comprises much of North Africa , excluding the fertile region on the Mediterranean Sea coast , the Atlas Mountains of the Maghreb , and the Nile
Valley in Egypt and Sudan . It stretches from the Red Sea in the east and the Mediterranean in the north to the Atlantic Ocean in the west , where the landscape
gradually changes from desert to coastal plains . To the south , it is bounded by the Sahel , a belt of semi-arid tropical savanna around the Niger River valley
and the Sudan Region of Sub-Saharan Africa . The Sahara can be divided into several regions including : the western Sahara , the central Ahaggar Mountains , the
Tibesti Mountains , the Aïr Mountains , the Ténéré desert , and the Libyan Desert . For several hundred thousand years , the Sahara has alternated between
desert and savanna grassland in a 41,000 year cycle caused by changes ( `` precession '' ) in the Earth 's axis as it rotates around the sun , which change the
location of the North African Monsoon . It is next expected to become green in about 15,000 years ( 17,000 AD ) .
</item 10>

<item 11>
OPEC
the petroleum industry Nationalization OPEC GECF Seven Sisters Standard Oil Oil market timelines Provinces and fields List of natural gas fields List of oil
fields East Midlands Oil Province East Texas Gulf of Mexico Niger Delta North Sea Permian Basin Persian Gulf Prudhoe Bay Oil Field Russia Venezuela Western
Canadian Sedimentary Basin Other topics Acronyms Oil shale gas Peak oil mitigation timing People Petrocurrency Petrodollar recycling Shale band Shale gas Swing
producer Unconventional oil heavy crude oil sands oil shale Companies and organisations Major petroleum companies Supermajors BP Chevron Eni ExxonMobil Royal
Dutch Shell Total National oil companies ADNOC ( UAE ) CNOOC ( China ) CNPC ( China ) Ecopetrol ( Colombia ) Gazprom ( Russia ) Iraq National Oil Company Indian
Oil Corporation KazMunayGas ( Kazakhstan ) Kuwait Petroleum Corporation Lotos ( Poland ) Nigerian National Petroleum Corporation NIOC ( Iran ) NISOC ( Iran )
OGDCL ( Pakistan ) ONGC ( India ) PDVSA ( Venezuela ) PKN Orlen ( Poland ) Pemex ( Mexico ) Pertamina ( Indonesia ) PetroBangla ( Bangladesh ) Petrobras (
Brazil ) PetroChina Petronas ( Malaysia ) Petrovietnam PTT ( Thailand )
</item 11>

<item 12>
Ring of Fire
Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin Guinean Forests of West Africa Niger Delta Inner Niger Delta Southern Africa Madagascar Central
Highlands ( Madagascar ) Northern Highlands Rhodesia North South Thembuland Succulent Karoo Nama Karoo Bushveld Highveld Fynbos Cape Floristic Region Kalahari
Desert Okavango Delta False Bay Hydra Bay Macro-regions Aethiopia Arab world Commonwealth realm East African montane forests Eastern Desert Equatorial Africa
Françafrique Gibraltar Arc Greater Middle East Islands of Africa List of countries where Arabic is an official language Mediterranean Basin MENA MENASA Middle
East Mittelafrika Negroland Northeast Africa Portuguese - speaking African countries Sahara Sahel Sub-Saharan Africa Sudan ( region ) Sudanian Savanna Tibesti
Mountains Tropical Africa Regions of Asia Central Greater Middle East Aral Sea Aralkum Desert Caspian Sea Dead Sea Sea of Galilee Transoxiana Turan Greater
Khorasan Ariana Khwarezm Sistan Kazakhstania Eurasian Steppe Asian Steppe Kazakh Steppe Pontic -- Caspian steppe Mongolian - Manchurian grassland Wild Fields
Yedisan Muravsky Trail Ural Ural Mountains Volga region Idel -
</item 12>

<item 13>
Sub-Saharan Africa
China , in particular , has emerged as an important investor . Oil and Minerals ( edit ) Phenakite from the Jos Plateau , Plateau State , Nigeria The region is
a major exporter to the world of gold , uranium , chrome , vanadium , antimony , coltan , bauxite , iron ore , copper and manganese . South Africa is a major
exporter of manganese as well as Chromium . A 2001 estimate is that 42 % of the world 's reserves of chromium may be found in South Africa . South Africa is the
largest producer of platinum , with 80 % of the total world 's annual mine production and 88 % of the world 's platinum reserve . Sub-Saharan Africa produces 33
% of the world 's bauxite with Guinea as the major supplier . Zambia is a major producer of copper . Democratic Republic of Congo is a major source of coltan .
Production from Congo is very small but has 80 % of proven reserves . Sub-saharan Africa is a major producer of gold , producing up to 30 % of global production
. Major suppliers are South Africa , Ghana , Zimbabwe , Tanzania , Guinea , and Mali .
</item 13>

<item 14>
Dead Sea
Congolese rainforests Ouaddaï highlands Ennedi Plateau East Africa African Great Lakes Albertine Rift East African Rift Great Rift Valley Gregory Rift Rift
Valley lakes Swahili coast Virunga Mountains Zanj Horn of Africa Afar Triangle Al - Habash Barbara Danakil Alps Danakil Desert Ethiopian Highlands Gulf of Aden
Gulf of Tadjoura Indian Ocean islands Comoros Islands North Africa Maghreb Barbary Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile
Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba Mountains Nubia The Sudans Upper Egypt Western Sahara West Africa Pepper Coast Gold
Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin Guinean Forests of West Africa Niger Delta Inner Niger Delta
Southern Africa Madagascar Central Highlands ( Madagascar ) Northern Highlands Rhodesia North South Thembuland Succulent Karoo Nama Karoo Bushveld Highveld
Fynbos Cape Floristic Region Kalahari Desert Okavango Delta False Bay Hydra Bay Macro-regions Aethiopia Arab world Commonwealth realm East African montane
forests Eastern Desert Equatorial Africa Françafrique Gibraltar Arc Greater Middle East
</item 14>

<item 15>
Petroleum industry in Nigeria
Additionally , Nigerian government officials have remained majority shareholders in the profits created by the production of Nigerian oil , leading to
government capturing of nearly all oil production , and citizens are not seeing socioeconomic benefits , and insist that oil companies should compensate people
. Production and exploration ( edit ) Satellite image of Niger Delta As of 2000 , oil and gas exports accounted for more than 98 % of export earnings and about
83 % of federal government revenue , as well as generating more than 14 % of its GDP . It also provides 95 % of foreign exchange earnings , and about 65 % of
government budgetary revenues . Nigeria 's proven oil reserves are estimated by the United States Energy Information Administration ( EIA ) at between 16 and 22
billion barrels ( 2.5 × 10 and 3.5 × 10 m ) , but other sources claim there could be as much as 35.3 billion barrels ( 5.61 × 10 m ) . Its reserves make Nigeria
the tenth most petroleum - rich nation , and by the far the most affluent in Africa .
</item 15>

<item 16>
Sub-Saharan Africa
Australia 31 Af : Sudan 466100 2007 est . Ecuador 33 Af : Eq. Guinea 368500 2007 est . Vietnam 38 Af : DR Congo 261000 2008 est . 39 Af : Gabon 243900 2007 est
. 40 Af : Sth Africa 199100 2007 est . 45 Af : Chad 156000 2008 est . Germany 53 Af : Cameroon 87400 2008 est . France 56 E : France 71400 2007 60 Af : Ivory
Coast 54400 2008 est . _ Af : Africa 10780400 2011 Russia Source : CIA.gov , World Facts Book > Oil exporters . As of 2009 , fifty percent of Africa is rural
with no access to electricity . Africa generates 47 GW of electricity , less than 0.6 % of the global market share . Many countries are affected by power
shortages . Because of rising prices in commodities such as coal and oil , thermal sources of energy are proving to be too expensive for power generation .
</item 16>

<item 17>
Sub-Saharan Africa
Major suppliers are South Africa , Ghana , Zimbabwe , Tanzania , Guinea , and Mali . South Africa had been first in the world in terms of gold production since
1905 , but in 2007 it moved to second place , according to GFMS , the precious metals consultancy . Uranium is major commodity from the region . Significant
suppliers are Niger , Namibia , and South Africa . Namibia was the number one supplier from Sub-Saharan Africa in 2008 . The region produces 49 % of the world
's diamonds . By 2015 , it is estimated that 25 % of North American oil will be from Sub-Saharan Africa , ahead of the Middle East . Sub-Saharan Africa has been
the focus of an intense race for oil by the West , China , India , and other emerging economies , even though it holds only 10 % of proven oil reserves , less
than the Middle East . This race has been referred to as the second Scramble for Africa . All reasons for this global scramble come from the reserves ' economic
benefits . Transportation cost is low and no pipelines have to be laid as in Central Asia .
</item 17>

<item 18>
OPEC
Country Region Membership Years Population ( 2016 est . ) Area ( km ) Oil Production ( bbl / day , 2016 ) Proven Reserves ( bbl , 2016 ) Algeria North Africa
1969 -- 40,606,052 2,381,740 1,348,361 12,200,000,000 Angola Southern Africa 2007 -- 28,813,463 1,246,700 1,769,615 8,423,000,000 Ecuador South America 1973 --
1992 , 2007 -- 16,385,068 283,560 548,421 8,273,000,000 Equatorial Guinea Central Africa 2017 -- 1,221,490 28,051 227,000 1,100,000,000 Gabon Central Africa
1975 -- 1995 , 2016 -- 1,979,786 267,667 210,820 2,000,000,000 Iran Middle East 1960 -- 80,277,428 1,648,000 3,990,956 157,530,000,
</item 18>

<item 19>
Petroleum industry in Nigeria
Retrieved 4 December 2012 . Retrieved 26 November 2012 Jump up ^ U.S. Energy Information Administration ( U.S. EIA ) , `` Nigeria Country Analysis Brief , ''
December 1997 . Jump up ^ http://www.oilandgascouncil.com/expert_insight_articles/review-nigeria-oil-gas-industry Jump up ^ Environmental Resources Managers Ltd
, Niger Delta Environmental Survey Final Report Phase I ; Volume I : Environmental and Socio - Economic Characteristics ( Lagos : Niger Delta Environmental
Survey , September 1997 ) ^ Jump up to : Nigeria : The Political Economy of Oil ISBN 0 - 19 - 730014 - 6 ( Khan , Ahmad ) Jump up ^ US Shuts its Door on Nigeria
's Oil Exports ( ThisDayLive.com ) ^ Jump up to : Nigerian Crude and Gas Industry ( NigeriaBusinessInfo.com ) ^ Jump up to : McLennan , James ; Stewart Williams
( Feb 2005 ) . Deepwater Africa reaches turning point . Oil & Gas Journal . Vol. 103 , 6 ; ABI / INFORM Global . pg. 18 Jump up ^ Khadija Sharife .
</item 19>

<item 20>
Petroleum industry in Nigeria
Mobil operates primarily out of the Qua Iboe Terminal in Akwa Ibom State , while Chevron owns the Escravos Terminal located in Delta State and has a storage
capacity of 3.6 million barrels ( 570,000 m ) . Agip operates the Brass Terminal in Brass , a town 113 kilometres ( 70 miles ) southwest of Port Harcourt and
has a storage capacity of 3,558,000 barrels ( 565,700 m ) . Texaco operates the Pennington Terminal . Offshore ( edit ) Oil companies in Africa investigate
offshore production as an alternative area of production . Deepwater production mainly involves underwater drilling that exists 400 metres ( 1,300 ft ) or more
below the surface of the water . By expanding to deep water drilling the possible sources for finding new oil reserves is expanded . Through the introduction of
deep water drilling 50 % more oil is extracted than before the new forms of retrieving the oil . Angola and Nigeria are the largest oil producers in Africa . In
Nigeria , the deepwater sector still has a large avenue to expand and develop .
</item 20>
=== END ITEM id=8a8b8679d5bfe18d ===

=== ITEM id=1f8969fd160cea30 ===
Gold sentences and facts:
Sentence 0: `` Lord Have Mercy on the Working Man '' is a song written by Kostas and recorded by American country music singer Travis Tritt . It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 .
  Fact 0.0: Lord Have Mercy on the Working Man is a song.
  Fact 0.1: Kostas wrote the song Lord Have Mercy on the Working Man.
  Fact 0.2: Travis Tritt, an American country music singer, recorded the song Lord Have Mercy on the Working Man.
  Fact 0.3: Lord Have Mercy on the Working Man was released in August 1992.
  Fact 0.4: Lord Have Mercy on the Working Man was the first of five singles from Travis Tritt's third studio album T-R-O-U-B-L-E.
  Fact 0.5: Lord Have Mercy on the Working Man became Travis Tritt's tenth entry on the Billboard Hot Country Singles & Tracks charts.
  Fact 0.6: The Billboard Hot Country Singles & Tracks chart is now called Hot Country Songs.
  Fact 0.7: Lord Have Mercy on the Working Man peaked at number 5 on the Billboard chart.
Sentence 1: `` Lord Have Mercy on the Working Man '' Single by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology `` Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' ( 1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 )
  Fact 1.0: Lord Have Mercy on the Working Man is a single by Travis Tritt from the album T-R-O-U-B-L-E.
  Fact 1.1: The B-side of the single is Lord Have Mercy on the Working Man (album version).
  Fact 1.2: The single was released on August 10, 1992.
  Fact 1.3: The single format is CD single.
  Fact 1.4: The genre of the single is country.
  Fact 1.5: The album version of the song has a length of 4:55.
  Fact 1.6: The label of the single is Warner Bros. Nashville.
  Fact 1.7: Kostas is the songwriter of Lord Have Mercy on the Working Man.
  Fact 1.8: Gregg Brown is the producer of Lord Have Mercy on the Working Man.
  Fact 1.9: The Travis Tritt singles chronology lists Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).
  Fact 1.10: The Travis Tritt singles chronology then repeats Nothing Short of Dying (1992), Lord Have Mercy on the Working Man (1992), and Can I Trust You with My Heart (1992).

Retrieved items:
<item 1>
“Lord Have Mercy on the Working Man,” released in August 1992 as the first single from Travis Tritt’s album *T-R-O-U-B-L-E*, addresses economic injustice facing
blue-collar workers. It features inventive percussion, guitar solos, and a star-studded backing chorus. Jack Cole directed its music video, which portrayed
personal oppression linked to government policy. Reviews were mixed, though some praised its populist message. The song peaked at No. 5 on the U.S. country
</item 1>

<item 2>
Lord Have Mercy on the Working Man
Chicago Tribune . Retrieved 28 August 2009 . ^ Jump up to : Whitburn , Joel ( 2006 ) . The Billboard Book of Top 40 Country Hits ( 2 ed . ) . Billboard Books .
p. 353 . ISBN 0 - 8230 - 8291 - 1 . Jump up ^ Walker , Teresa M. ( 4 September 1992 ) . `` Travis Tritt 's rockin ' country '' . Gainesville Sun . Archived from
the original on 12 July 2012 . Retrieved 28 August 2009 . Jump up ^ Larsen , Dave ( 18 September 1992 ) . `` Recordings on review '' . Dayton Daily News .
Retrieved 28 August 2009 . Jump up ^ Nash , Alanna ( 4 September 1992 ) . `` T-R-O-U-B-L-E in mind '' . Entertainment Weekly . Retrieved 28 August 2009 . Jump
up ^ Billboard , August 15 , 1992 Jump up ^ Ellison , Curtis W.
</item 2>

<item 3>
Lord Have Mercy on the Working Man
Music video ( edit ) Jack Cole directed the song 's music video . In the book Country Music Culture : From Hard Times to Heaven , Curtis W. Ellison wrote that
the song 's music video `` confronted a litany of personal oppressions attributed to government policy '' that coincided with Bill Clinton 's presidential
campaign . Chart performance ( edit ) `` Lord Have Mercy on the Working Man '' spent 20 weeks on the Billboard Hot Country Singles & Tracks ( now Hot Country
Songs ) charts in 1992 , peaking at number 5 . The song also reached number 10 on the Canadian RPM Country Tracks charts . Chart ( 1992 ) Peak position Canada
Country Tracks ( RPM ) 10 US Hot Country Songs ( Billboard ) 5 References ( edit ) ^ Jump up to : T-R-O-U-B-L-E ( cassette insert ) . Travis Tritt . Warner
Bros. Records . 1992 . 45048 . Jump up ^ Hurst , Jack ( 13 August 1992 ) . `` Satellite show Travis Tritt to launch new album from Park West '' . Chicago
Tribune . Retrieved 28 August 2009 .
</item 3>

<item 4>
The excerpt lists sources about “God Save the Queen,” including works by Richard Grant White (1861), Charles Anderson Dana (1882), Robert Baden-Powell (1908),
and Percy Dearmer and Ralph Vaughan Williams (1925), as well as *Hymns Ancient and Modern* (1982), official Kneller Hall versions, and Jeffrey Richards’s
*Imperialism and Music* (2002).
</item 4>

<item 5>
Scholes rejects attributing “God Save the Queen” to Dr Henry Carey: Carey never claimed authorship, and his son’s 1795 claim sought a government pension and
inconsistently credited Carey with writing parts after his 1743 death. A first performance at a 1740 dinner for Admiral Vernon is also claimed. Scholes
recommends “traditional,” or “traditional; earliest known version by John Bull (1562–1628).” The English Hymnal gives no composer, dating
</item 5>

<item 6>
“Lord Have Mercy on the Working Man” is a Travis Tritt song discussed in country-music reviews and chart references, including Billboard, RPM, and Joel
Whitburn’s *Billboard Book of Top 40 Country Hits*. The supplied excerpt lists related 1992 reviews and places the song among singles from Tritt’s
*T-R-O-U-B-L-E* era, alongside other releases in his discography.
</item 6>

<item 7>
The modern “God Save the King/Queen” tune has been linked to Henry Purcell’s music and the Scottish carol “Remember O Thou Man,” though scholars disputed
several origin claims. Its earliest near-modern published version appeared in *Thesaurus Musicus* in 1744, with some differences from today’s melody. It spread
in Scotland and England in 1745, after Charles Edward Stuart’s landing, and appeared in *The Gentleman’s Magazine*. London theatres performed it
</item 7>

<item 8>
God Save the Queen
Dr Henry Carey : Scholes refutes this attribution : first on the grounds that Carey himself never made such a claim ; second , when the claim was made by Carey
's son ( in 1795 ) , it was in support of a request for a pension from the British Government ; and third , the younger Carey claimed that his father , who died
in 1743 , had written parts of the song in 1745 . It has also been claimed that the work was first publicly performed by Carey during a dinner in 1740 in honour
of Admiral Edward `` Grog '' Vernon , who had captured the Spanish harbour of Porto Bello ( then in Gran Colombia , now in Panamá ) during the War of Jenkins '
Ear . Scholes recommends the attribution `` traditional '' or `` traditional ; earliest known version by John Bull ( 1562 -- 1628 ) '' . The English Hymnal (
musical editor Ralph Vaughan Williams ) gives no attribution , stating merely `` 17th or 18th cent . '' Original lyrics ( edit ) God save great George our king
God save our noble king , God save the king !
</item 8>

<item 9>
Lord Have Mercy on the Working Man
( 1995 ) . Country Music Culture : From Hard Times to Heaven . Univ . Press of Mississippi . p. 233 . ISBN 0 - 87805 - 722 - 6 . Retrieved 28 August 2009 . Jump
up ^ `` Top RPM Country Tracks : Issue 1864 . '' RPM . Library and Archives Canada . November 28 , 1992 . Retrieved August 15 , 2013 . Jump up ^ `` Travis Tritt
Chart History ( Hot Country Songs ) '' . Billboard . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Travis Tritt singles Country Club ``
Country Club '' `` Help Me Hold On '' `` I 'm Gonna Be Somebody '' `` Put Some Drive in Your Country '' `` Drift Off to Dream '' It 's All About to Change ``
Here 's a Quarter ( Call Someone Who Cares ) '' `` Anymore '' `` The Whiskey Ai n't Workin ' '' ( With Marty Stuart ) `` Nothing Short of Dying '' T-R-O-U-B-L-E
`` Lord Have Mercy on the Working Man '' ``
</item 9>

<item 10>
Lord Have Mercy on the Working Man
Critical reception ( edit ) Teresa M. Walker , in her review for the Gainesville Sun , said that with the assistance from superstars on the final chorus , the
song `` should shoot up the charts . '' Dave Larsen of the Dayton Daily News cited it as one of the stronger tracks on the album , saying that the album ``
works best when Tritt sticks with the populist approach . '' Alanna Nash of Entertainment Weekly said of the song , `` Tritt finds a solid image for his laborer
's lament ( ... ) But the melody is so slight that he resorts to an acoustic arrangement that evokes Jimmie Rodgers and the young Roy Acuff . '' Deborah Evans
Price , of Billboard magazine gave the song a mixed review , saying that while the final chorus of song features famous country artists , it was too bad that
the entire song is n't as strong as the last verse . Music video ( edit ) Jack Cole directed the song 's music video .
</item 10>

<item 11>
God Save the Queen
Bid strife and hatred cease Bid hope and joy increase Spread universal peace God save us all ! Historic alternative verses ( edit ) Around 1745 , anti-Jacobite
sentiment was captured in a verse appended to the song , with a prayer for the success of Field Marshal George Wade 's army then assembling at Newcastle . These
words attained some short - term use , although they did not appear in the published version in the October 1745 Gentleman 's Magazine . This verse was first
documented as an occasional addition to the original anthem by Richard Clark in 1822 , and was also mentioned in a later article on the song , published by the
Gentleman 's Magazine in October 1836 . Therein , it is presented as an `` additional verse ... though being of temporary application only ... stored in the
memory of an old friend ... who was born in the very year 1745 , and was thus the associate of those who heard it first sung '' , the lyrics given being : Lord
, grant that Marshal Wade , May by thy mighty aid , Victory bring . May he sedition hush , and like a torrent rush , Rebellious Scots to crush , God save the
King .
</item 11>

<item 12>
Lord Have Mercy on the Working Man
It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard
Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 . Contents ( hide ) 1 Content 2 Critical reception 3 Music video 4
Chart performance 5 References 6 External links Content ( edit ) `` Lord Have Mercy on the Working Man '' is a moderate up - tempo whose lyrics centralize on a
theme of economic injustice towards blue collar workers . The instrumentation features various forms of percussion from Sam Bacco , including crotales , wobble
board , spoons and a broom . Richard Bennett and Wendell Cox play guitar solos before the third verse , and Brooks & Dunn , T. Graham Brown , George Jones ,
Little Texas , Dana McVicker , Tanya Tucker and Porter Wagoner all sing background vocals on the final chorus .
</item 12>

<item 13>
“Lord Have Mercy on the Working Man” is a country song written by Kostas and recorded by Travis Tritt. Released as a Warner Bros. Nashville CD single on August
10, 1992, it appeared on Tritt’s album *T-R-O-U-B-L-E*. Gregg Brown produced the 4:55 album version. It followed “Nothing Short of Dying” and preceded “Can I
Trust You with My Heart” in Tritt’s singles chronology.
</item 13>

<item 14>
Lord Have Mercy on the Working Man
On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lord_Have_Mercy_on_the_Working_Man&oldid=789364103 '' Categories : 1992 singles
Travis Tritt songs Songs written by Kostas ( songwriter ) Warner Bros. Records singles 1992 songs Hidden categories : Articles with hAudio microformats
Singlechart usages for Canadacountry Singlechart called without artist Singlechart called without song Singlechart usages for Billboardcountrysongs Talk
Contents About Wikipedia Add links This page was last edited on 6 July 2017 , at 22 : 41 . Text is available under the Creative Commons Attribution - ShareAlike
License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the
Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
Lord Have Mercy on the Working Man
Ai n't Country '' My Honky Tonk History `` The Girl 's Gone Wild '' `` What Say You '' ( with John Mellencamp ) `` I See Me '' The Storm `` You Never Take Me
Dancing '' `` Something Stronger Than Me '' The Calm After ... `` Sometimes Love Just Ai n't Enough '' ( With Tyler Reese ) Other songs `` This One 's Gonna
Hurt You ( For a Long , Long Time ) '' ( with Marty Stuart ) `` Take It Easy '' `` The Devil Comes Back to Georgia '' ( With Mark O'Connor , Charlie Daniels ,
Johnny Cash , and Marty Stuart ) `` Honky Tonkin 's What I Do Best '' ( With Marty Stuart ) `` Hope '' `` Here 's Your Sign ( Get the Picture ) '' ( With Bill
Engvall ) `` Same Old Train '' `` Out of Control Raging Fire '' ( with Patty Loveless ) `` Southern Boy '' ( with Charlie Daniels ) `` Bible Belt '' ( with
Little Feat ) `` Move It On Over '' `` Lonesome , On'ry and Mean '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 15>

<item 16>
What a Friend We Have in Jesus
The tune was in the labor protest movement due to its wide popularity . `` Dump the Bosses Off Your Backs '' ( words by John Brill ) was published in the IWW ``
Little Red Songbook '' and has been recorded by dozens of artists including Utah Phillips , Anne Feeney , and Joe Glazer . A Norwegian version was used in the
film Trollhunter . Published versions ( edit ) Rise Up Singing , page 98 The Lutheran Hymnal , hymn # 457 References ( edit ) Wikisource has original text
related to this article : What a Friend We Have in Jesus Jump up ^ `` What a Friend We Have in Jesus '' . Retrieved 2007 - 05 - 03 . Jump up ^ Polack , W.G. (
1941 ) . Handbook to the Lutheran Hymnal . St. Louis : Concordia . p. 323 . Jump up ^ `` Washington Phillips discography '' . wirz.de . Retrieved August 24 ,
2015 . Jump up ^ George Washington Phillips : Jesus Is My Friend at AllMusic .
</item 16>

<item 17>
Lord Have Mercy on the Working Man
Dying '' T-R-O-U-B-L-E `` Lord Have Mercy on the Working Man '' `` Can I Trust You with My Heart '' `` T-R-O-U-B-L-E '' `` Looking Out for Number One '' ``
Worth Every Mile '' Ten Feet Tall and Bulletproof `` Foolish Pride '' `` Ten Feet Tall and Bulletproof '' `` Between an Old Memory and Me '' `` Tell Me I Was
Dreaming '' Greatest Hits : From the Beginning `` Sometimes She Forgets '' `` Only You ( And You Alone ) '' The Restless Kind `` More Than You 'll Ever Know ''
`` Where Corn Do n't Grow '' `` She 's Going Home with Me '' `` Helping Me Get Over You '' ( With Lari White ) `` Still in Love with You '' No More Looking over
My Shoulder `` If I Lost You '' `` No More Looking Over My Shoulder '' `` Start the Car '' Down the Road I Go `` Best of Intentions '' `` It 's a Great Day to
Be Alive '' `` Love of a Woman '' `` Modern Day Bonnie and Clyde '' Strong Enough `` Strong Enough to Be Your Man '' `` Country Ai n't Country '' My Honky Tonk
History `` The Girl 's Gone Wild '' ``
</item 17>

<item 18>
Lord Have Mercy on the Working Man
Lord Have Mercy on the Working Man - wikipedia Lord Have Mercy on the Working Man Jump to : navigation , search `` Lord Have Mercy on the Working Man '' Single
by Travis Tritt from the album T-R-O-U-B-L-E B - side `` Lord Have Mercy on the Working Man '' ( album version ) Released August 10 , 1992 Format CD single
Genre Country Length 4 : 55 ( album version ) Label Warner Bros. Nashville Songwriter ( s ) Kostas Producer ( s ) Gregg Brown Travis Tritt singles chronology ``
Nothing Short of Dying '' ( 1992 ) `` Lord Have Mercy on the Working Man '' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Nothing Short of Dying '' (
1992 ) ' `` Lord Have Mercy on the Working Man '' ' ( 1992 ) `` Can I Trust You with My Heart '' ( 1992 ) `` Lord Have Mercy on the Working Man '' is a song
written by Kostas and recorded by American country music singer Travis Tritt .
</item 18>

<item 19>
God Save the Queen
The first music proper , a performance of the National Anthem was programmed by Christopher Strachey on the Mark II Manchester Electronic Computer at same venue
, in 1951 . Later that year , short extracts of three pieces , the first being the National Anthem , were recorded there by a BBC outside broadcasting unit :
the other pieces being `` Ba Ba Black Sheep , and `` In the Mood '' . Researchers at the University of Canterbury , Christchurch restored the acetate master
disc in 2016 and the results may be heard on Soundcloud . Reception ( edit ) The philosopher and reformer Jeremy Bentham praised `` God Save the King '' in 1796
: `` the melody recommending itself by beauty to the most polished ears , and by its simplicity to the rudest ear . A song of this complexion , implanted by the
habit of half a century in the mass of popular sentiment , can not be refused a place in the inventory of the national blessings . '' Ludwig van Beethoven wrote
`` I have to show the English a little of what a blessing ' God Save the King ' is '' . Alex Marshall , the British author of Republic or Death !
</item 19>

<item 20>
The excerpts trace several songs and works: golf’s “fore” may come from “fore-caddie,” while Colonel Bogey’s whistle inspired a march; “Wade in the Water” is a
1901-published spiritual with disputed Underground Railroad meanings; and hymns by Spafford and Scriven express faith and comfort. They also note Mozart’s
Symphony No. 40 and Barrett Browning’s love sonnets. Most material concerns “God Save the King/Queen”: its uncertain
</item 20>
=== END ITEM id=1f8969fd160cea30 ===

=== ITEM id=ad2325399cb82202 ===
Gold sentences and facts:
Sentence 0: In negotiation theory , the best alternative to a negotiated agreement or BATNA is the most advantageous alternative course of action a party can take if negotiations fail and an agreement can not be reached . BATNA is the key focus and the driving force behind a successful negotiator . A party should generally not accept a worse resolution than its BATNA . Care should be taken , however , to ensure that deals are accurately valued , taking into account all considerations , such as relationship value , time value of money and the likelihood that the other party will live up to their side of the bargain . These other considerations are often difficult to value , since they are frequently based on uncertain or qualitative considerations , rather than easily measurable and quantifiable factors .
  Fact 0.0: In negotiation theory, the best alternative to a negotiated agreement (BATNA) is the most advantageous course of action a party can take if negotiations fail and no agreement can be reached.
  Fact 0.1: BATNA is the key focus of a successful negotiator.
  Fact 0.2: BATNA is the driving force behind a successful negotiator.
  Fact 0.3: A party should generally not accept a resolution worse than its BATNA.
  Fact 0.4: Care should be taken to ensure that deals are accurately valued.
  Fact 0.5: Deal valuation should take into account all considerations.
  Fact 0.6: Relationship value is a consideration in valuing a deal.
  Fact 0.7: Time value of money is a consideration in valuing a deal.
  Fact 0.8: The likelihood that the other party will live up to its side of the bargain is a consideration in valuing a deal.
  Fact 0.9: The other considerations are often difficult to value.
  Fact 0.10: The other considerations are frequently based on uncertain or qualitative considerations.
  Fact 0.11: The other considerations are qualitative rather than easily measurable and quantifiable factors.

Retrieved items:
<item 1>
Bond (finance)
situation Squeeze out Staggered board of directors Stock swap Super-majority amendment Tag - along right Takeover Reverse Tender offer Leverage Debt
restructuring Debtor - in - possession financing Financial sponsor Leveraged buyout Leveraged recapitalization High - yield debt Private equity Project finance
Valuation Accretion / dilution analysis Adjusted present value Associate company Business valuation Conglomerate discount Cost of capital Weighted average
Discounted cash flow Economic Value Added Enterprise value Fairness opinion Financial modeling Free cash flow Free cash flow to equity Market value added
Minority interest Modigliani -- Miller theorem Net present value Pure play Real options Residual income Stock valuation Sum - of - the - parts analysis Tax
shield Terminal value Valuation using multiples List of investment banks Outline of finance Debt Instruments Bonds Corporate Debenture Government Municipal
Loans Business loan Consumer lending Loan shark Payday loan Predatory lending Usury Management Bankruptcy Consolidation Management plan Relief Restructuring
Debt - snowball method Debtor - in - possession ( DIP ) financing Loan guarantee Collection Evasion Bad debt Charge - off Collection agency Compliance Debt
bondage Debtors ' prison Distraint Garnishment Phantom debt Strategic default Tax refund interception Markets Consumer Corporate Government Municipal Venture
Buyer Deposit account Fixed income Money market Securitization
</item 1>

<item 2>
Camp David Accords
This tactic went against the intentions of both the West and the East , which were to revive the Geneva Conference . The gesture stemmed from an eagerness to
enlist the help of the NATO countries in improving the ailing Egyptian economy , a belief that Egypt should begin to focus more on its own interests than on the
interests of the Arab world , and a hope that an agreement with Israel would catalyze similar agreements between Israel and her other Arab neighbors and help
solve the Palestinian problem . Prime Minister Begin 's response to Sadat 's initiative , though not what Sadat or Carter had hoped , demonstrated a willingness
to engage the Egyptian leader . Like Sadat , Begin also saw many reasons why bilateral talks would be in his country 's best interests . It would afford Israel
the opportunity to negotiate only with Egypt instead of with a larger Arab delegation that might try to use its size to make unwelcome or unacceptable demands .
Israel felt Egypt could help protect Israel from other Arabs and Eastern communists . In addition , the commencement of direct negotiations between leaders --
summit diplomacy -- would distinguish Egypt from her Arab neighbors .
</item 2>

<item 3>
Best alternative to a negotiated agreement
( 2004 ) . `` Cultural Differences and Cognitive Dynamics : Expanding the Cognitive Perspective on Negotiation '' . In Gelfand , Michele J. ; Brett , Jeanne M.
The Handbook of Negotiation and Culture . Stanford University Press . pp. 45 -- 70 . ISBN 978 - 0 - 8047 - 4586 - 4 . Jump up ^ Myerson , Roger B. `` Nash
Equilibrium and the History of Economic Theory '' ( PDF ) . Nash Equilibrium and the History of Economic Theory . Journal of Economic Literature . Retrieved 1
October 2012 . Jump up ^ Hawkins and Steiner , Jeff and Neil . `` The Nash Equilibrium Meets Batna '' ( PDF ) . Gamed Therory Varied Uses in ADR . Harvard
University Press . Archived from the original ( PDF ) on February 28 , 2013 . Retrieved 1 October 2012 .
</item 3>

<item 4>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 4>

<item 5>
Bond (finance)
An alternative process for bond issuance , which is commonly used for smaller issues and avoids this cost , is the private placement bond . Bonds sold directly
to buyers may not be tradeable in the bond market . Historically an alternative practice of issuance was for the borrowing government authority to issue bonds
over a period of time , usually at a fixed price , with volumes sold on a particular day dependent on market conditions . This was called a tap issue or bond
tap . Features ( edit ) Principal ( edit ) 1978 $1,000 U.S. Treasury Bond Nominal , principal , par , or face amount is the amount on which the issuer pays
interest , and which , most commonly , has to be repaid at the end of the term . Some structured bonds can have a redemption amount which is different from the
face amount and can be linked to performance of particular assets . Maturity ( edit ) The issuer has to repay the nominal amount on the maturity date . As long
as all due payments have been made , the issuer has no further obligations to the bond holders after the maturity date .
</item 5>

<item 6>
Best alternative to a negotiated agreement
See also ( edit ) Conflict resolution research Opportunity cost References ( edit ) Jump up ^ Best Alternative to a Negotiated Agreement Negotiation Experts
Jump up ^ Best Alternative to a Negotiated Agreement YArooms Jump up ^ Negotiation , Readings , Exercises and Cases , Roy J. Lewicki ^ Jump up to : Nolan -
Haley , Jaqueline M ( 2001 ) . Alternative Dispute Resolution in a Nutshell . Thomson West . pp. 39 -- 50 . ISBN 978 - 0 - 314 - 18014 - 8 . ^ Jump up to :
Fisher and Ury , Roger and William ( 2011 ) . Getting to YES . Penguin Books . pp. 1 -- 170 . ISBN 978 - 0 - 14 - 311875 - 6 . Jump up ^ Gulliver , P.H ( 1979 )
. Disputes and Negotiation : A Cross Culture Perspective . Academic Press . p. 287 . Jump up ^ Morris , Michael W. ; Gelfand , Michele J. ( 2004 ) .
</item 6>

<item 7>
Bond (finance)
average life Yield curve Yield spread Yield to maturity Z - spread Securitized products Asset - backed security Collateralized debt obligation Collateralized
mortgage obligation Commercial mortgage - backed security Mortgage - backed security Bond options Callable bond Convertible bond Embedded option Exchangeable
bond Extendible bond Puttable bond Institutions Commercial Mortgage Securities Association ( CMSA ) International Capital Market Association ( ICMA ) Securities
Industry and Financial Markets Association ( SIFMA ) Corporate finance and investment banking Capital structure Convertible debt Exchangeable debt Mezzanine
debt Pari passu Preferred equity Second lien debt Senior debt Senior secured debt Shareholder loan Stock Subordinated debt Warrant Transactions ( terms /
conditions ) Equity offerings At - the - market offering Book building Bookrunner Corporate spin - off Equity carve - out Follow - on offering Greenshoe Reverse
Initial public offering Private placement Public offering Rights issue Seasoned equity offering Secondary market offering Underwriting Mergers and acquisitions
Buy side Control premium Demerger Divestment Drag - along right Management due diligence Managerial entrenchment Minority discount Pitch book Pre-emption right
Proxy fight Post-merger integration Sell side Shareholder rights plan Special - purpose entity Special situation Squeeze out Staggered board of directors Stock
swap Super-majority amendment Tag - along right
</item 7>

<item 8>
Board of directors
The articles were held to constitute a contract by which the members had agreed that `` the directors and the directors alone shall manage . '' The new approach
did not secure immediate approval , but it was endorsed by the House of Lords in Quin & Axtens v Salmon ( 1909 ) AC 442 and has since received general
acceptance . Under English law , successive versions of Table A have reinforced the norm that , unless the directors are acting contrary to the law or the
provisions of the Articles , the powers of conducting the management and affairs of the company are vested in them . The modern doctrine was expressed in John
Shaw & Sons ( Salford ) Ltd v Shaw ( 1935 ) 2 KB 113 by Greer LJ as follows : A company is an entity distinct alike from its shareholders and its directors .
Some of its powers may , according to its articles , be exercised by directors , certain other powers may be reserved for the shareholders in general meeting .
If powers of management are vested in the directors , they and they alone can exercise these powers .
</item 8>

<item 9>
Bond (finance)
The net proceeds that the issuer receives are thus the issue price , less issuance fees . The market price of the bond will vary over its life : it may trade at
a premium ( above par , usually because market interest rates have fallen since issue ) , or at a discount ( price below par , if market rates have risen or
there is a high probability of default on the bond ) . Others ( edit ) Indentures and Covenants -- An indenture is a formal debt agreement that establishes the
terms of a bond issue , while covenants are the clauses of such an agreement . Covenants specify the rights of bondholders and the duties of issuers , such as
actions that the issuer is obligated to perform or is prohibited from performing . In the U.S. , federal and state securities and commercial laws apply to the
enforcement of these agreements , which are construed by courts as contracts between issuers and bondholders . The terms may be changed only with great
difficulty while the bonds are outstanding , with amendments to the governing document generally requiring approval by a majority ( or super-majority ) vote of
the bondholders .
</item 9>

<item 10>
Bond (finance)
The security firm takes the risk of being unable to sell on the issue to end investors . Primary issuance is arranged by bookrunners who arrange the bond issue
, have direct contact with investors and act as advisers to the bond issuer in terms of timing and price of the bond issue . The bookrunner is listed first
among all underwriters participating in the issuance in the tombstone ads commonly used to announce bonds to the public . The bookrunners ' willingness to
underwrite must be discussed prior to any decision on the terms of the bond issue as there may be limited demand for the bonds . In contrast , government bonds
are usually issued in an auction . In some cases , both members of the public and banks may bid for bonds . In other cases , only market makers may bid for
bonds . The overall rate of return on the bond depends on both the terms of the bond and the price paid . The terms of the bond , such as the coupon , are fixed
in advance and the price is determined by the market . In the case of an underwritten bond , the underwriters will charge a fee for underwriting .
</item 10>

<item 11>
Truman Doctrine
Tajikistan Turkmenistan Uzbekistan East China Hong Kong Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives
Nepal Pakistan ( military relations ) Sri Lanka Southeast Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West
Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab
Emirates Yemen Europe East Belarus Bulgaria Czech Republic Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland
Latvia Lithuania Norway Sweden United Kingdom South Andorra Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San
Marino Serbia Slovenia Spain Vatican City West Austria Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji
Kiribati Marshall Islands Micronesia Nauru New Zealand Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii
Republic of Texas Russian Empire Soviet Union Multilateral relations Arab League European Union Latin America United Nations Third Border Initiative
International organizations ( hide ) Doctrines , policies , concepts Presidential doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor
policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell
</item 11>

<item 12>
Best alternative to a negotiated agreement
History ( edit ) BATNA was developed by negotiation researchers Roger Fisher and William Ury of the Harvard Program on Negotiation ( PON ) , in their series of
books on Principled negotiation that started with Getting to YES , unwittingly duplicating the game theory concept of a disagreement point from bargaining
problems pioneered by Nobel Laureate John Forbes Nash decades earlier . A Nash Equilibrium is reached among a group of players when no player can benefit from
changing strategies if every other player sticks to their current strategy . For example , Amy and Phil are in Nash Equilibrium if Amy is making the best
decision she can , taking into account Phil 's decision , and Phil is making the best decision he can , taking into account Amy 's decision . Likewise , a group
of players are in Nash Equilibrium if each one is making the best decision that he or she can , taking into account the decisions of the others .
</item 12>

<item 13>
Camp David Accords
The agreement will also include arrangements for assuring internal and external security and public order . A strong local police force will be established ,
which may include Jordanian citizens . In addition , Israeli and Jordanian forces will participate in joint patrols and in the manning of control posts to
assure the security of the borders . ( 3 . ) When the self - governing authority ( administrative council ) in the West Bank and Gaza is established and
inaugurated , the transitional period of five years will begin . As soon as possible , but not later than the third year after the beginning of the transitional
period , negotiations will take place to determine the final status of the West Bank and Gaza and its relationship with its neighbors and to conclude a peace
treaty between Israel and Jordan by the end of the transitional period . These negotiations will be conducted among Egypt , Israel , Jordan and the elected
representatives of the inhabitants of the West Bank and Gaza ... The negotiations shall be based on all the provisions and principles of UN Security Council
Resolution 242 . The negotiations will resolve , among other matters , the location of the boundaries and the nature of the security arrangements .
</item 13>

<item 14>
Best alternative to a negotiated agreement
Others may employ a soft style , which is friendly , trusting , compromising , and conflict avoiding . According to Fisher and Ury , when hard negotiators meet
soft negotiators , the hard negotiators usually win their position , but at the cost of potentially damaging the long term relationship between the parties .
Attractive alternatives are needed to develop a strong BATNA . In the best - selling book Getting to YES : Negotiating Agreement Without Giving In , the authors
give 3 suggestions of how to accomplish this : Inventing a list of actions one might take if no agreement is reached Converting some of the more promising ideas
and transforming them into tangible and partial alternatives Selecting the alternative that sounds best In negotiations involving different cultures , all
parties need to account for cultural cognitive behaviors and should not let judgments and biases affect the negotiation . The individual should be separate from
the objective . The purpose here , as Gulliver mentions , is for negotiation parties to be aware . Preparation at all levels , including prejudice - free
thoughts , emotion - free behavior , bias - free behavior are helpful according to Morris and Gelfand .
</item 14>

<item 15>
Bond (finance)
A European callable has only one call date . This is a special case of a Bermudan callable . An American callable can be called at any time until the maturity
date . A death put is an optional redemption feature on a debt instrument allowing the beneficiary of the estate of a deceased bondholder to put ( sell ) the
bond back to the issuer at face value in the event of the bondholder 's death or legal incapacitation . This is also known as a `` survivor 's option '' .
Sinking fund provision of the corporate bond indenture requires a certain portion of the issue to be retired periodically . The entire bond issue can be
liquidated by the maturity date ; if not , the remainder is called balloon maturity . Issuers may either pay to trustees , which in turn call randomly selected
bonds in the issue , or , alternatively , purchase bonds in open market , then return them to trustees . Bonds are often identified by its international
securities identification number , or ISIN , which is a 12 digit alphanumeric code that uniquely identifies debt securities .
</item 15>

<item 16>
Capital punishment in Australia
Archived from the original on 11 May 2015 . Capital punishment Retentionist countries Afghanistan Bahamas Bangladesh Belarus Botswana China Cuba Egypt India
Indonesia Iran Iraq Jamaica Japan Jordan Lebanon Malaysia Nigeria North Korea Pakistan Saint Kitts and Nevis Saudi Arabia Singapore Somalia Syria Taiwan
Thailand United Arab Emirates United States Vietnam Yemen Abolitionist in practice countries Kenya Laos Maldives Russia South Korea Sri Lanka Tajikistan Tonga
Abolitionist for ordinary crimes only Brazil Guatemala Israel Abolitionist countries Armenia Australia Austria Azerbaijan Belgium Bhutan Bulgaria Canada Croatia
Cyprus Denmark Estonia Finland France Germany Greece Hungary Ireland Italy Latvia Liechtenstein Lithuania Luxembourg Macedonia Mexico Mongolia Netherlands New
Zealand Norway Philippines Poland Portugal Romania San Marino Serbia South Africa Spain Suriname Sweden Switzerland Turkey Ukraine United Kingdom Uzbekistan
Venezuela Current methods Hanging Shooting / firing squad Lethal injection Electrocution Gas inhalation Beheading Stoning Crucifixion Ancient methods Bestiarii
Damnatio ad bestias Blood eagle Blowing from a gun Brazen bull Boiling Breaking wheel Burial Burning Crushing Disembowelment Dismemberment Drowning Republican
marriage Elephant Falling Flaying Garrote Hanged ,
</item 16>

<item 17>
Best alternative to a negotiated agreement
Retrieved 1 October 2012 . External links ( edit ) BATNA Explained by David Venter Alternative definition of BATNA Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Best_alternative_to_a_negotiated_agreement&oldid=819966880 '' Categories : Negotiation Dispute resolution Business
terms Hidden categories : Articles needing more detailed references Articles needing additional references from July 2013 All articles needing additional
references All articles lacking reliable references Articles lacking reliable references from July 2013 All articles with unsourced statements Articles with
unsourced statements from October 2007 Articles lacking reliable references from February 2015 Wikipedia articles needing page number citations from July 2013
Talk Contents About Wikipedia Deutsch Español Հայերեն Polski Edit links This page was last edited on 12 January 2018 , at 08 : 19 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization .
</item 17>

<item 18>
Best alternative to a negotiated agreement
, a non-profit organization . About Wikipedia
</item 18>

<item 19>
Best alternative to a negotiated agreement
Contents ( hide ) 1 Overview 2 History 3 See also 4 References 5 External links Overview ( edit ) The BATNA is often seen by negotiators not as a safety net ,
but rather as a point of leverage in negotiations . Although a negotiator 's alternative options should , in theory , be straightforward to evaluate , the
effort to understand which alternative represents a party 's BATNA is often not invested . Options need to be actual and actionable to be of value , however
without the investment of time , options will frequently be included that fail on one of these criteria . Most managers overestimate their BATNA whilst
simultaneously investing too little time into researching their real options . This can result in poor or faulty decision making and negotiating result .
Negotiators also need to be aware of the other negotiator 's BATNA and to identify how it compares to what they are offering . Some people may adopt aggressive
, coercive , threatening and / or deceptive techniques , this is known as a hard negotiation style ; a theoretical example of this is adversarial approach style
negotiation . Others may employ a soft style , which is friendly , trusting , compromising , and conflict avoiding .
</item 19>

<item 20>
Best alternative to a negotiated agreement
Best alternative to a negotiated agreement - wikipedia Best alternative to a negotiated agreement Jump to : navigation , search This article needs additional
citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . (
July 2013 ) ( Learn how and when to remove this template message ) In negotiation theory , the best alternative to a negotiated agreement or BATNA is the most
advantageous alternative course of action a party can take if negotiations fail and an agreement can not be reached . BATNA is the key focus and the driving
force behind a successful negotiator . A party should generally not accept a worse resolution than its BATNA . Care should be taken , however , to ensure that
deals are accurately valued , taking into account all considerations , such as relationship value , time value of money and the likelihood that the other party
will live up to their side of the bargain . These other considerations are often difficult to value , since they are frequently based on uncertain or
qualitative considerations , rather than easily measurable and quantifiable factors .
</item 20>
=== END ITEM id=ad2325399cb82202 ===
