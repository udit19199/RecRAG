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

=== ITEM id=5500471bc50e668e ===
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
The most productive region of the nation is the coastal Niger Delta Basin in the Niger Delta or `` South - south '' region which encompasses 78 of the 159 oil
fields . Most of Nigeria 's oil fields are small and scattered , and as of 1990 , these small unproductive fields accounted for 62.1 % of all Nigerian
production . This contrasts with the sixteen largest fields which produced 37.9 % of Nigeria 's petroleum at that time . As a result of the numerous small
fields , an extensive and well - developed pipeline network has been engineered to transport the crude oil . Also because of the lack of highly productive
fields , money from the jointly operated ( with the federal government ) companies is constantly directed towards petroleum exploration and production . Nigeria
's petroleum is classified mostly as `` light '' and `` sweet '' , as the oil is largely free of sulphur . Nigeria is the largest producer of sweet oil in OPEC
. This sweet oil is similar in composition to petroleum extracted from the North Sea . This crude oil is known as `` Bonny light '' .
</item 1>

<item 2>
Nigeria, Africa’s largest oil producer and an OPEC member since 1971, depends heavily on petroleum: by 2000, oil and gas generated over 98% of export earnings,
83% of federal revenue, and 14% of GDP. Estimated reserves range from 16–22 billion barrels, with some estimates reaching 35.3 billion. Government officials
capture most profits, while citizens see few benefits and demand compensation. Refineries operate poorly or are defunct,
</item 2>

<item 3>
Sub-Saharan Africa attracts major investment, including from China, and is rich in minerals: it produces about 30% of global gold, 33% of bauxite, 49% of
diamonds, and most platinum; South Africa dominates platinum and chromium, while Zambia leads copper and the DRC holds major coltan reserves. Niger, Namibia,
and South Africa supply uranium. Despite only 10% of proven oil reserves, the region draws intense global competition because offshore oil is relatively easy
and
</item 3>

<item 4>
OPEC
the petroleum industry Nationalization OPEC GECF Seven Sisters Standard Oil Oil market timelines Provinces and fields List of natural gas fields List of oil
fields East Midlands Oil Province East Texas Gulf of Mexico Niger Delta North Sea Permian Basin Persian Gulf Prudhoe Bay Oil Field Russia Venezuela Western
Canadian Sedimentary Basin Other topics Acronyms Oil shale gas Peak oil mitigation timing People Petrocurrency Petrodollar recycling Shale band Shale gas Swing
producer Unconventional oil heavy crude oil sands oil shale Companies and organisations Major petroleum companies Supermajors BP Chevron Eni ExxonMobil Royal
Dutch Shell Total National oil companies ADNOC ( UAE ) CNOOC ( China ) CNPC ( China ) Ecopetrol ( Colombia ) Gazprom ( Russia ) Iraq National Oil Company Indian
Oil Corporation KazMunayGas ( Kazakhstan ) Kuwait Petroleum Corporation Lotos ( Poland ) Nigerian National Petroleum Corporation NIOC ( Iran ) NISOC ( Iran )
OGDCL ( Pakistan ) ONGC ( India ) PDVSA ( Venezuela ) PKN Orlen ( Poland ) Pemex ( Mexico ) Pertamina ( Indonesia ) PetroBangla ( Bangladesh ) Petrobras (
Brazil ) PetroChina Petronas ( Malaysia ) Petrovietnam PTT ( Thailand )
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
Petroleum industry in Nigeria - wikipedia Petroleum industry in Nigeria Jump to : navigation , search Nigeria is the largest oil and gas producer in Africa .
Crude oil from the delta basin comes in two types : light , and comparatively heavy -- the lighter around 36 gravity and the heavier , 20 -- 25 gravity . Both
types are paraffinic and low in sulfur . The gates of the oil refinery in Port Harcourt Contents ( hide ) 1 History of oil exploration 2 Production and
exploration 2.1 Offshore 2.2 Natural gas 2.3 Downstream 3 Current manufacturing 4 History and politics 4.1 Colonial legacy ( 1800s -- 1960s ) 4.2 Implications
and causes of civil war ( 1966 -- 1970 ) 4.3 Industry nationalisation ( 1970 -- 1979 ) 4.4 Attempted democracy and debt ( 1979 -- 1983 ) 4.5 Return to military
rule and electoral annulment ( 1983 -- 1993 ) 4.6 An environment of crisis ( 1993 -- present ) 5 Operating agreements 5.
</item 6>

<item 7>
Nigeria’s natural-gas reserves exceed 5,300 km³—about three times its oil reserves. The jointly operated Nigerian LNG project began production in 1999;
Chevron’s Escravos project aims to produce 4.5 million m³ daily. A 2008 Gas Master Plan sought to expand production and supply power stations amid electricity
shortages. The delayed West African Gas Pipeline is intended to serve Benin, Togo, Ghana, and Côte d’Ivoire.
</item 7>

<item 8>
Sub-Saharan Africa
Barbary Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba
Mountains Nubia The Sudans Upper Egypt Western Sahara West Africa Pepper Coast Gold Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf
of Guinea Niger Basin Guinean Forests of West Africa Niger Delta Inner Niger Delta Southern Africa Madagascar Central Highlands ( Madagascar ) Northern
Highlands Rhodesia North South Thembuland Succulent Karoo Nama Karoo Bushveld Highveld Fynbos Cape Floristic Region Kalahari Desert Okavango Delta False Bay
Hydra Bay Macro-regions Aethiopia Arab world Commonwealth realm East African montane forests Eastern Desert Equatorial Africa Françafrique Gibraltar Arc Greater
Middle East Islands of Africa List of countries where Arabic is an official language Mediterranean Basin MENA MENASA Middle East Mittelafrika Negroland
Northeast Africa Portuguese - speaking African countries Sahara Sahel Sub-Saharan Africa Sudan ( region ) Sudanian Savanna Tibesti Mountains Tropical Africa
Regions of Asia Central Greater Middle East Aral Sea Aralkum Desert Caspian Sea Dead Sea Sea of Galilee Transoxiana Turan Greater Khorasan
</item 8>

<item 9>
Petroleum industry in Nigeria
Additionally , Nigerian government officials have remained majority shareholders in the profits created by the production of Nigerian oil , leading to
government capturing of nearly all oil production , and citizens are not seeing socioeconomic benefits , and insist that oil companies should compensate people
. Production and exploration ( edit ) Satellite image of Niger Delta As of 2000 , oil and gas exports accounted for more than 98 % of export earnings and about
83 % of federal government revenue , as well as generating more than 14 % of its GDP . It also provides 95 % of foreign exchange earnings , and about 65 % of
government budgetary revenues . Nigeria 's proven oil reserves are estimated by the United States Energy Information Administration ( EIA ) at between 16 and 22
billion barrels ( 2.5 × 10 and 3.5 × 10 m ) , but other sources claim there could be as much as 35.3 billion barrels ( 5.61 × 10 m ) . Its reserves make Nigeria
the tenth most petroleum - rich nation , and by the far the most affluent in Africa .
</item 9>

<item 10>
Dead Sea
Congolese rainforests Ouaddaï highlands Ennedi Plateau East Africa African Great Lakes Albertine Rift East African Rift Great Rift Valley Gregory Rift Rift
Valley lakes Swahili coast Virunga Mountains Zanj Horn of Africa Afar Triangle Al - Habash Barbara Danakil Alps Danakil Desert Ethiopian Highlands Gulf of Aden
Gulf of Tadjoura Indian Ocean islands Comoros Islands North Africa Maghreb Barbary Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile
Darfur Gulf of Aqaba Lower Egypt Lower Nubia Middle Egypt Nile Delta Nuba Mountains Nubia The Sudans Upper Egypt Western Sahara West Africa Pepper Coast Gold
Coast Slave Coast Ivory Coast Cape Palmas Cape Mesurado Guinea region Gulf of Guinea Niger Basin Guinean Forests of West Africa Niger Delta Inner Niger Delta
Southern Africa Madagascar Central Highlands ( Madagascar ) Northern Highlands Rhodesia North South Thembuland Succulent Karoo Nama Karoo Bushveld Highveld
Fynbos Cape Floristic Region Kalahari Desert Okavango Delta False Bay Hydra Bay Macro-regions Aethiopia Arab world Commonwealth realm East African montane
forests Eastern Desert Equatorial Africa Françafrique Gibraltar Arc Greater Middle East
</item 10>

<item 11>
Sub-Saharan Africa
Australia 31 Af : Sudan 466100 2007 est . Ecuador 33 Af : Eq. Guinea 368500 2007 est . Vietnam 38 Af : DR Congo 261000 2008 est . 39 Af : Gabon 243900 2007 est
. 40 Af : Sth Africa 199100 2007 est . 45 Af : Chad 156000 2008 est . Germany 53 Af : Cameroon 87400 2008 est . France 56 E : France 71400 2007 60 Af : Ivory
Coast 54400 2008 est . _ Af : Africa 10780400 2011 Russia Source : CIA.gov , World Facts Book > Oil exporters . As of 2009 , fifty percent of Africa is rural
with no access to electricity . Africa generates 47 GW of electricity , less than 0.6 % of the global market share . Many countries are affected by power
shortages . Because of rising prices in commodities such as coal and oil , thermal sources of energy are proving to be too expensive for power generation .
</item 11>

<item 12>
Sub-Saharan Africa
According to the World Bank , the economic growth rate in the region had risen to 4.7 % in 2013 , with a rate of 5.2 % forecasted for 2014 . This continued rise
was attributed to increasing investment in infrastructure and resources as well as steady expenditure per household . Energy and power ( edit ) Main article :
Mineral industry of Africa Oil production by country ( with other key actors of African or oil economy ) Rank Area bb / day Year Like ... _ W : World 85540000
2007 est . 01 E : Russia 9980000 2007 est . 02 Ar : Saudi Arb 9200000 2008 est . 04 As : Libya 4725000 2008 est . Iran 10 Af : Nigeria / Africa 2352000 2011 est
. Norway 15 Af : Algeria 2173000 2007 est . 16 Af : Angola 1910000 2008 est . 17 Af : Egypt 1845000 2007 est . 27 Af : Tunisia 664000 2007 est . Australia 31 Af
: Sudan 466100 2007 est .
</item 12>

<item 13>
Petroleum industry in Nigeria
An open - air market for illegal crude oil operates off the Niger Delta , called the Togo Triangle . Natural gas ( edit ) Natural gas reserves are well over
5,300 km ( 187 × 10 ^ cu ft ) , the gas reserves are three times as substantial as the crude oil reserves . The biggest natural gas initiative is the Nigerian
Liquified Natural Gas Company , which is operated jointly by several companies and the state . It began exploration and production in 1999 . Chevron is also
attempting to create the Escravos Gas Utilization project which will be capable of producing 4,500,000 m ( 160 × 10 ^ cu ft ) per day . gas reserves . In 2008 ,
the government prepared a Gas Master Plan that was intended to promote natural gas production and encourage the supply of natural gas to domestic power stations
so as to help alleviate the country 's electricity shortages . There is also an export gas pipeline , known as the West African Gas Pipeline , in the works but
has encountered numerous setbacks . The pipeline would allow for transportation of natural gas to Benin , Ghana , Togo , and Cote d'Ivoire .
</item 13>

<item 14>
The table lists 14 OPEC members across Africa, the Middle East and South America, with membership dates ranging from 1960 onward. In 2016, OPEC had about 478.5
million people and covered 12.15 million km². Its oil production was 35.2 million barrels per day and proven reserves totaled 1.209 trillion barrels—44% of
world production and 73% of reserves. Saudi Arabia had the highest listed production; Venezuela the largest reserves
</item 14>

<item 15>
Petroleum industry in Nigeria
Mobil operates primarily out of the Qua Iboe Terminal in Akwa Ibom State , while Chevron owns the Escravos Terminal located in Delta State and has a storage
capacity of 3.6 million barrels ( 570,000 m ) . Agip operates the Brass Terminal in Brass , a town 113 kilometres ( 70 miles ) southwest of Port Harcourt and
has a storage capacity of 3,558,000 barrels ( 565,700 m ) . Texaco operates the Pennington Terminal . Offshore ( edit ) Oil companies in Africa investigate
offshore production as an alternative area of production . Deepwater production mainly involves underwater drilling that exists 400 metres ( 1,300 ft ) or more
below the surface of the water . By expanding to deep water drilling the possible sources for finding new oil reserves is expanded . Through the introduction of
deep water drilling 50 % more oil is extracted than before the new forms of retrieving the oil . Angola and Nigeria are the largest oil producers in Africa . In
Nigeria , the deepwater sector still has a large avenue to expand and develop .
</item 15>

<item 16>
Sub-Saharan Africa
Ivory Coast ) : 20 -- 25 Gur More : 5 Senegambian Fula ( West Africa ) : 40 Wolof : 8 Afro - Asiatic Chadic Hausa : 50 Nilo - Saharan Saharan Kanuri : 10
Songhai : 5 Zarma : 5 Economy ( edit ) Main article : Economy of Africa The Athlone Power Station in Cape Town , South Africa In the mid-2010s , private capital
flows to Sub-Saharan Africa -- primarily from the BRICs , private - sector investment portfolios , and remittances -- began to exceed official development
assistance . As of 2011 , Africa is one of the fastest developing regions in the world . Six of the world 's ten fastest - growing economies over the previous
decade were situated below the Sahara , with the remaining four in East and Central Asia . Between 2011 and 2015 , the economic growth rate of the average
nation in Africa is expected to surpass that of the average nation in Asia . Sub-Saharan Africa is by then projected to contribute seven out of the ten fastest
growing economies in the world .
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
Nigeria is Africa’s largest oil and gas producer. Crude from the Niger Delta basin comes in lighter (about 36° API) and heavier (20–25° API) varieties; both are
paraffinic and low in sulfur. The article covers exploration and production, offshore resources, natural gas, refining and manufacturing, and the industry’s
colonial, political, and economic history.
</item 18>

<item 19>
Sub-Saharan Africa
Transportation cost is low and no pipelines have to be laid as in Central Asia . Almost all reserves are offshore , so political turmoil within the host country
will not directly interfere with operations . Sub-Saharan oil is viscous , with a very low sulfur content . This quickens the refining process and effectively
reduces costs . New sources of oil are being located in Sub-Saharan Africa more frequently than anywhere else . Of all new sources of oil , 1⁄3 are in
Sub-Saharan Africa . Agriculture ( edit ) Agricultural fields in Rwanda 's Eastern Province Sub-Saharan Africa has more variety of grains than anywhere in the
world . Between 13,000 and 11,000 BCE wild grains began to be collected as a source of food in the cataract region of the Nile , south of Egypt . The collecting
of wild grains as source of food spread to Syria , parts of Turkey , and Iran by the eleventh millennium BCE . By the tenth and ninth millennia southwest Asians
domesticated their wild grains , wheat , and barley after the notion of collecting wild grains spread from the Nile . Numerous crops have been domesticated in
the region and spread to other parts of the world .
</item 19>

<item 20>
Sub-Saharan Africa
China , in particular , has emerged as an important investor . Oil and Minerals ( edit ) Phenakite from the Jos Plateau , Plateau State , Nigeria The region is
a major exporter to the world of gold , uranium , chrome , vanadium , antimony , coltan , bauxite , iron ore , copper and manganese . South Africa is a major
exporter of manganese as well as Chromium . A 2001 estimate is that 42 % of the world 's reserves of chromium may be found in South Africa . South Africa is the
largest producer of platinum , with 80 % of the total world 's annual mine production and 88 % of the world 's platinum reserve . Sub-Saharan Africa produces 33
% of the world 's bauxite with Guinea as the major supplier . Zambia is a major producer of copper . Democratic Republic of Congo is a major source of coltan .
Production from Congo is very small but has 80 % of proven reserves . Sub-saharan Africa is a major producer of gold , producing up to 30 % of global production
. Major suppliers are South Africa , Ghana , Zimbabwe , Tanzania , Guinea , and Mali .
</item 20>
=== END ITEM id=5500471bc50e668e ===

=== ITEM id=e0c8623d626948d3 ===
Gold sentences and facts:
Sentence 0: This article covers the professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions , including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
  Fact 0.0: This article covers the professional life of George W. Bush.
  Fact 0.1: George W. Bush was the 43rd President of the United States.
  Fact 0.2: Bush was elected President in 2000.
  Fact 0.3: Before his election as President, Bush held numerous other positions.
  Fact 0.4: Bush was an oil executive.
  Fact 0.5: Bush was an owner of the Texas Rangers baseball team.
  Fact 0.6: Bush was Governor of Texas.
  Fact 0.7: The article Governorship of George W. Bush is a see-also reference.

Retrieved items:
<item 1>
2017 World Series
Hinch Bench Coach 26 Alex Cora First Base Coach 48 Rich Dauer Third Base Coach 8 Gary Pettis Pitching Coach 56 Brent Strom Hitting Coach 39 Dave Hudgens
Assistant Hitting Coach 55 Alonzo Powell Bullpen Coach 52 Craig Bjornson Bullpen Catcher 85 Javier Bracamonte Bullpen Catcher 96 Carlos Muñoz Regular season
American League Division Series American League Championship Series Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion
Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles
Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm
Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental
League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The
Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! ''
</item 1>

<item 2>
Professional life of George W. Bush
Jump up ^ `` CNN.com - White House defends Bush handling of stock sale - July 3 , 2002 '' . Jump up ^ `` Files : Bush Knew Firm 's Plight Before Stock Sale '' .
Washington Post . 2002 - 07 - 21 . Retrieved 2007 - 01 - 02 . Jump up ^ http://www.austinchronicle.com/issues/vol17/issue19/pols.bush.html Jump up ^ `` Team
Player - Texas - Joe Nick Patoski '' . Jump up ^ `` ESPN.com - Major League Baseball - Friday : Bush gets to know Texas '' . Jump up ^ `` Bush Was n't Always a
Front - Runner '' . Washington Post . 1999 - 10 - 17 . Retrieved 2007 - 04 - 07 .
</item 2>

<item 3>
Professional life of George W. Bush
Professional life of George W. Bush - wikipedia Professional life of George W. Bush Jump to : navigation , search George W. Bush This article covers the
professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions
, including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
Contents ( hide ) 1 Business 1.1 Texas Rangers and allegations of insider trading 1.2 Early political career 2 See also 3 References Business ( edit ) Bush
began his industry career in 1979 , when he established Arbusto Energy , an oil and gas exploration company he financed with his education trust fund surplus
and money from other investors , including Dorothy Bush , Lewis Lehrman , William Henry Draper III , Bill Gammell , and James R. Bath , the last of whom
represented Salem bin Laden , a half - brother and cousin of Osama bin Laden .
</item 3>

<item 4>
2017 World Series
Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J. Hinch World Series
Championships ( 1 ) 2017 League pennants ( 2 ) National League : 2005 American League : 2017 Division titles ( 8 ) NL West : 1980 1981 1986 NL Central : 1997
1998 1999 2001 AL West : 2017 Wild card titles ( 3 ) NL : 2004 2005 AL : 2015 Minors AAA : Fresno Grizzlies AA : Corpus Christi Hooks A Adv. : Buies Creek
Astros A : Quad Cities River Bandits Short A : Tri-City ValleyCats Rookie : GCL Astros Rivalries Texas Rangers Media TV AT&T SportsNet Southwest Radio Houston
Astros Radio Network Announcers Todd Kalas Geoff Blum Seasons ( 57 ) 1960s 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970s 1970 1971 1972 1973 1976
</item 4>

<item 5>
2005 World Series
2016 2017 2018 Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards
Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid
Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's
2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four (
Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo !
'' Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 5>

<item 6>
Houston Astros
In November 2010 , Drayton McLane announced that the Astros were being put up for sale . McLane stated that because the Astros were one of the few franchises in
Major League Baseball with only one family as the owners , he was planning his estate . McLane was 75 years old as of November 2011 . In March 2011 , local
Houston businessman Jim Crane emerged as the front - runner to purchase the franchise . In the 1980s , Crane founded an air freight business which later merged
with CEVA Logistics , and later founded Crane Capital Group . McLane and Crane had a previous handshake agreement for the franchise in 2008 , but Crane abruptly
changed his mind and broke off discussions . Crane also attempted to buy the Chicago Cubs in 2008 and the Texas Rangers during their 2010 bankruptcy auction .
Crane came under scrutiny because of previous allegations of discriminatory hiring practices regarding women and minorities , among other issues . This delayed
MLB 's approval process . During the summer of 2011 , a frustrated Crane hinted that the delays might threaten the deal .
</item 6>

<item 7>
Houston Astros
Louis Browns ( 1902 -- 1953 ) Washington Senators I ( 1901 -- 1960 ) Washington Senators II ( 1961 -- 1971 ) Championship play List of champions Championship
Series Division Series Wild Card winners Related articles Designated hitter Professional baseball National League Organization Parent league : Major League
Baseball Partner league : American League Honorary president : Bill Giles Current teams East Atlanta Braves Miami Marlins New York Mets Philadelphia Phillies
Washington Nationals Central Chicago Cubs Cincinnati Reds Milwaukee Brewers Pittsburgh Pirates St. Louis Cardinals West Arizona Diamondbacks Colorado Rockies
Los Angeles Dodgers San Diego Padres San Francisco Giants Former , relocated , and disestablished teams 19th - century National League teams Boston Beaneaters /
Braves ( 1883 -- 1952 ) Milwaukee Braves ( 1953 -- 1965 ) Brooklyn Dodgers ( 1883 -- 1957 ) New York Giants ( 1883 -- 1957 ) Houston Colt .
</item 7>

<item 8>
Professional life of George W. Bush
In 1984 , Bush sold the company , hurt in the wake of the 1979 energy crisis , to Spectrum 7 , another Texas gas exploration firm . Under the terms of the sale
, Bush became CEO . Spectrum 7 lost revenue and was merged into Harken Energy Corporation in 1986 , with Bush becoming a director of Harken . Texas Rangers and
allegations of insider trading ( edit ) After working on his father 's successful 1988 presidential campaign , Bush learned from fellow Yale alumnus William
DeWitt , Jr. , that family friend Eddie Chiles wanted to sell the Texas Rangers baseball franchise along with the new sports stadium ; built on land acquired
under eminent domain law and built under funding financed through taxpayers ' funds backed by a bond issued for its debt . In April 1989 , Bush assembled a
group of investors from his father 's close friends , including fellow fraternity brother Roland W. Betts ; the group bought an 86 % share of the Rangers for
$75 million . Bush received a 2 % share by investing $606,302 , of which $500,000 was a bank loan .
</item 8>

<item 9>
Professional life of George W. Bush
attorneys controversy Email controversy Judicial appointments Supreme Court controversies Cabinet Pardons Impeachment efforts Life Presidential library Early
life Military service controversy ( Killian documents controversy and authenticity issues ) Professional life Governorship of Texas Prairie Chapel Ranch Bush
compound Clinton Bush Haiti Fund Speeches Axis of evil Mission Accomplished State of the Union address 2002 2003 2005 2006 2007 2008 Elections United States
House of Representatives elections , 1978 Texas gubernatorial election 1994 1998 Presidential campaign 2000 Republican Party presidential primaries , 2000
Republican National Convention 2000 United States presidential election , 2000 Bush v. Gore United States presidential election , 2004 Public image Bushisms
Nicknames As the subject of books and films Fictionalized portrayals Miss Me Yet ? Books A Charge to Keep ( 1999 ) Decision Points ( 2010 ) 41 : A Portrait of
My Father ( 2014 ) Portraits of Courage ( 2017 ) Family Laura Bush ( wife ) Barbara Pierce Bush ( daughter ) Jenna Bush Hager ( daughter ) George H.W.
</item 9>

<item 10>
2005 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 10>

<item 11>
Professional life of George W. Bush
Against the advice of his counsel , Bush repaid the loan by selling $848,000 worth of stock in Harken Energy . Harken reported significant financial losses
within a year of this sale , triggering allegations of insider trading . On March 27 , 1992 , the Securities and Exchange Commission concluded that Bush had a
`` preexisting plan '' to sell , that Bush had a `` relatively limited role in Harken management '' , and that it had not seen evidence of insider trading . The
subsequent SEC investigation ended in 1992 with a memo stating `` it appears that Bush did not engage in illegal insider trading , '' but noted that the memo ``
must in no way be construed as indicating that the party has been exonerated or that no action may ultimately result '' . Critics allege that this decision was
strongly influenced by the makeup of the SEC at the time , which heavily favored Bush . The chairman at the time was Richard Breeden , a good friend of the Bush
family 's who had been nominated to the SEC by President George H.W. Bush and who had been a lawyer in James Baker 's firm , Baker Botts .
</item 11>

<item 12>
2017 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 12>

<item 13>
2005 World Series
Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago , Illinois Franchise History Seasons Owners and
executives Managers Players Opening Day starting pitchers first - round draft picks Broadcasters Team records Award winners No - hitters Ballparks South Side
Park Comiskey Park Guaranteed Rate Field Spring training : * Recreation Park Palm Springs Stadium Plant Field Al Lopez Field Payne Park Ed Smith Stadium Tucson
Electric Park Camelback Ranch Culture and lore 1994 bat burglary 2008 Blackout Game Andy the Clown Armour Square / Bridgeport Black Sox Scandal Curse of the
Black Sox Eight Men Out Field of Dreams Shoeless Joe ( novel ) Captain Stubby and the Buccaneers Disco Demolition Night `` Do n't Stop Believin ' '' Gene Honda
The Hitless Wonders `` Let 's Go ,
</item 13>

<item 14>
Houston Astros
45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards Players Managers Owners and executives First - round draft
picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid Park Spring training : Geronimo Park Cocoa Expo Stadium
Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's 2015 AL Wild Card Game Houston Strong Culture AstroTurf
Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four ( Jim Bouton book ) The Bad News Bears in Breaking Training
Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo ! '' Sunshine Kids Darryl Kile Award Key personnel Owner :
Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 14>

<item 15>
Professional life of George W. Bush
Securities and Exchange Commission ( SEC ) ruled that it would not charge Bush with insider trading . On June 22 , Bush sold his 212,140 shares of stock anyway
for a net profit of $848,560 . The very next quarter , Harken announced losses of $23 million , which continued to the end of the year when the stock ``
plummeted from $4 to $1.25 '' . As President , Bush has refused to authorize the SEC to release its full report on the Harken investigation . When the Rangers
franchise was sold for $250 million in 1998 , at a total profit of $170 million , Bush personally received $14.9 million for his $600,000 investment . As
managing general partner of the Rangers , Bush assisted the team 's media relations and the construction of a new stadium . Many in Arlington protested that the
stadium was paid for with public funds , and when the stadium title was given to the Texas Rangers Organization , it effectively allowed Bush to cash out public
funds . His public role generated valuable goodwill and reinforced name recognition throughout Texas .
</item 15>

<item 16>
Professional life of George W. Bush
In House of Bush , House of Saud , Craig Unger notes that at the time of Bush 's sale , Harken Energy `` was expected to run out of money in just three days ''
( p. 123 ) . In a last - ditch attempt to save the company , Harken was advised by the endowment fund of Harvard University to spin off two of its lower -
performing divisions . `` According to a Harken memo , if the plan did not go through , the company had ' no other source of immediate financing . ' '' Bush had
already taken out a $500,000 loan and sought Harken 's general counsel for advice . The reply was explicit : `` The act of trading , particularly if close in
time to the receipt of the inside information , is strong evidence that the insider 's investment decision was based on the inside information ... the insider
should be advised not to sell '' . This memo was turned over by Bush 's attorney the day after the U.S. Securities and Exchange Commission ( SEC ) ruled that it
would not charge Bush with insider trading .
</item 16>

<item 17>
2017 World Series
2018 World Series 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Related programs ESPN Major League Baseball
Major League Baseball Game of the Week Sunday Night Baseball Commentators All - Star Game ALCS ALDS NLCS NLDS World Series Lore 1998 Major League Baseball home
run record chase Death of Osama bin Laden Grand Slam Single Tie - breaker games 1998 NL Wild Card Playoff 1999 NL Wild Card Playoff 2007 NL Wild Card Playoff
2008 AL Central Playoff 2009 AL Central Playoff 2013 AL Wild Card tie - breaker Divisional Series games The Flip Play `` The Bug Game '' Roy Halladay 's
postseason no - hitter `` The Illegal Slide Game '' `` The 53 - Minute 7th Inning '' World Series games The Last Night of the Yankee Dynasty Game 6 of the 2011
World Series Walk - off Obstruction Chicago Cubs Steve Bartman ( 2003 ) Curse of the Billy Goat New York Yankees Yankees -- Red Sox rivalry Curse of the
</item 17>

<item 18>
2005 World Series
Chris Widger 38 Pablo Ozuna 43 Dámaso Marte 45 Bobby Jenks 46 Neal Cotts 51 Luis Vizcaíno 52 José Contreras 56 Mark Buehrle Manager 13 Ozzie Guillén Bench Coach
3 Harold Baines First Base Coach 30 Tim Raines Third Base Coach 28 Joey Cora Pitching Coach 21 Don Cooper Hitting Coach 29 Greg Walker Bullpen Coach 53 Art
Kusnyer Bullpen Catcher 59 Man - soo Lee General Manager Kenny Williams Regular season American League Division Series American League Championship Series 2005
MLB season by team AL East Baltimore Boston New York Tampa Bay Toronto AL Central Chicago Cleveland Detroit Kansas City Minnesota AL West Los Angeles Oakland
Seattle Texas NL East Atlanta Florida New York Philadelphia Washington NL Central Chicago Cincinnati Houston Milwaukee Pittsburgh St.
</item 18>

<item 19>
American League
Louis Browns ( 1902 -- 1953 ) Washington Senators I ( 1901 -- 1960 ) Washington Senators II ( 1961 -- 1971 ) Championship play List of champions Championship
Series Division Series Wild Card winners Related articles Designated hitter Professional baseball Major League Baseball ( 2018 ) American League East Baltimore
Orioles Boston Red Sox New York Yankees Tampa Bay Rays Toronto Blue Jays Central Chicago White Sox Cleveland Indians Detroit Tigers Kansas City Royals Minnesota
Twins West Houston Astros Los Angeles Angels Oakland Athletics Seattle Mariners Texas Rangers National League East Atlanta Braves Miami Marlins New York Mets
Philadelphia Phillies Washington Nationals Central Chicago Cubs Cincinnati Reds Milwaukee Brewers Pittsburgh Pirates St. Louis Cardinals West Arizona
Diamondbacks Colorado Rockies Los Angeles Dodgers San Diego Padres San Francisco Giants Schedule Spring training Opening Day Jackie Robinson Day Civil Rights
Game All - Star Game Interleague play International games World Baseball Classic Postseason World Series Champions NL NL Champions NLCS NLDS AL AL Champions
ALCS ALDS Wild Card Game Appearances Streaks Droughts Series Business Draft Rule 5 Players Association Highest paid players Luxury tax Lockouts / strikes Winter
Meetings Hot stove league Transactions Media Logo Radio Television MLB.
</item 19>

<item 20>
Professional life of George W. Bush
Bush and who had been a lawyer in James Baker 's firm , Baker Botts . The SEC 's general counsel at the time was James Doty , who had been appointed by
President H.W. Bush and as a lawyer in James Baker 's firm , Baker Botts had represented George W. Bush when arrangements were made to acquire the Texas Rangers
baseball franchise ( although Doty recused himself from the investigation . ) . With Baker Botts representing W. Bush , the Saudi BinLaden family and W. Bush 's
funding conduit James R. Bath , Doty was involved in the frivilous litigation campaign launched in the attempt to intimidate BinLaden middleman James R Bath 's
business partner ( ( Charles W. ( `` Bill '' ) White ) ) into cooperating with the attempted cover - up of secret BinLaden Family funding of W. Bush 's
campaigns and businesses . Bush 's own lawyer was Robert Jordan , who had been `` partners with both Doty and Breeden at Baker Botts and who later became George
W. Bush 's ambassador to Saudi Arabia '' .
</item 20>
=== END ITEM id=e0c8623d626948d3 ===

=== ITEM id=c1f98d3d44cfd558 ===
Gold sentences and facts:
Sentence 0: Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 . A sequel , Deadpool 3 , is in development .
  Fact 0.0: Deadpool 2 is scheduled to be released in the United States on May 18, 2018.
  Fact 0.1: A sequel, Deadpool 3, is in development.

Retrieved items:
<item 1>
Deadpool 2
In January 2018 , the film 's release was moved up to May 18 , 2018 . A month later , Terry Crews was revealed to have a role in the film , the character
Shatterstar was confirmed to be appearing , and the production returned to Vancouver for six days of reshoots under a new working title , Daisy . While some
reports emerged by mid-March claiming that the reshoots were due to poor audience responses during test screenings of the film , and consisted of sweeping
changes , the film was soon confirmed to be testing better than the original did , up to 98 out of 100 over three different tests ( compared to a maximum score
of 91 during tests of the first film ) . Because of this , the reshoots were adding more of the elements that audiences responded positively to , including
additional material featuring Cable and Domino . By the end of the month , two hours - worth of filming had taken place in Los Angeles for a then - secret cameo
appearance , and the film 's first full trailer was released .
</item 1>

<item 2>
Deadpool 2
Cable 's inclusion in the potential sequel was confirmed by the character Deadpool , breaking the fourth wall , in the post-credit scene of the first film .
Domino , a character with connections to Cable in the comics , was also believed to be featured in the sequel . By the first film 's release , 20th Century Fox
had green - lit a sequel , with writers Rhett Reese and Paul Wernick returning to write the screenplay . Though director Tim Miller and producer / star Ryan
Reynolds were not confirmed for the sequel at the time , Fox was `` intent on keeping the creative team together '' . Miller and Reynolds ' involvement was
confirmed at the 2016 CinemaCon that April , though Miller had still not formally signed on to direct the sequel yet . He began work developing the script with
the writers , while Reynolds had signed a new contract granting him `` casting approval and other creative controls '' . It has to tonally and stylistically be
as fresh and original ( as the first film ) . That 's a big challenge especially because they had 10 years to gestate on the first movie and we do n't have that
kind of time on the second movie .
</item 2>

<item 3>
Deadpool 2
Reynolds , a fan of Leitch 's John Wick , said the director `` really understands those Deadpool sensibilities and where we need to take the franchise from here
. '' He added that Leitch `` can make a movie on an ultra tight minimal budget look like it was shot for 10 -- 15 times what it cost . '' Pre-production Reese
and Wernick had completed multiple drafts of the script by January 2017 , saying , `` It 's taken different twists and turns , but it 's really coalescing '' ;
the film was still on track to begin filming that year . The pair felt a responsibility to explore the team X-Force , which includes Deadpool , Cable , and
Domino in the comics , with Reese saying the sequel 's purpose `` is not to set up X-Force ( but ) it will likely set up X-Force . '' He did clarify that though
the film will be `` populated with a lot of characters ... it is still Deadpool 's movie '' .
</item 3>

<item 4>
Deadpool 2
As part of a promotion for the film with beverage company Mike 's Harder , Sister Margaret 's School for Wayward Girls -- the fictional bar featured in the
films -- will be emulated in pop - ups at the Alligator Lounge in New York from April 26 -- 28 and the Slipper Clutch in Los Angeles from May 10 -- 12 . The pop
- ups will respectively serve pizza and chimichangas , traditionally Deadpool 's favorite food , as well as Deadpool - inspired Harder drinks . The campaign
also includes the chance to win a trip to the film 's premiere through Harder , and the Los Angeles pop - up will benefit the nonprofit DTLA Film Festival . Box
office projection Initial box office projections for the film in March 2018 expected it to gross $100 million over its opening weekend in the United States and
Canada , with a final domestic total expected to be lower than that of the first film ( $363 million ) at around $242 million . On April 20 , 2018 , both
Fandango and Regal Cinemas announced that Deadpool 2 was the best pre-selling R - rated film in their respective histories .
</item 4>

<item 5>
Deadpool 2
The film is directed by David Leitch from a script by Rhett Reese , Paul Wernick , and Ryan Reynolds , with Reynolds starring in the title role alongside Josh
Brolin , Morena Baccarin , Julian Dennison , Zazie Beetz , T.J. Miller , Brianna Hildebrand , Jack Kesy , and Stefan Kapičić . In Deadpool 2 , Deadpool forms
the team X-Force to protect a young mutant from Cable . Plans for a sequel to Deadpool began before that film 's release , and were confirmed in February 2016 .
Though the original creative team of Reynolds , Reese , Wernick , and director Tim Miller were quickly set to return for the second film , Miller left the
project in October 2016 due to creative differences with Reynolds , and was soon replaced by Leitch . An extensive casting search took place to fill the role of
Cable , with Brolin ultimately cast ; the casting of Beetz as Domino was also noteworthy . Filming took place in British Columbia , Canada , from June to
October 2017 . During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident .
</item 5>

<item 6>
Deadpool 2
Officially titling the film Deadpool 2 , the trailer also revealed that Crews was portraying Bedlam ; that Delaney was in the film , portraying Peter ; and that
Bill Skarsgård also had a role . The film 's final trailer , released a month later , confirmed that Lewis Tan would portray Shatterstar , joining Domino ,
Bedlam , and Peter as members of the X-Force in the film . Music Deadpool composer Junkie XL chose not to return for the sequel due to Miller 's departure . In
October 2017 , Tyler Bates was hired to write the score for the film . Release Deadpool 2 is set to be released in the United States on May 18 , 2018 . It was
previously scheduled for release on June 1 of that year . Marketing For the Fox presentation at CineEurope 2017 in June , Reynolds made a video message
featuring himself in costume as Deadpool from the film 's set . The first teaser poster , which pays homage to Norman Rockwell 's 1943 painting Freedom from
Want , was released that November .
</item 6>

<item 7>
Deadpool 2
Deadpool 2 - wikipedia Deadpool 2 Jump to : navigation , search Deadpool 2 Teaser poster Directed by David Leitch Produced by Simon Kinberg Ryan Reynolds Lauren
Shuler Donner Written by Rhett Reese Paul Wernick Ryan Reynolds Based on Deadpool by Rob Liefeld Fabian Nicieza Starring Ryan Reynolds Josh Brolin Morena
Baccarin Julian Dennison Zazie Beetz T.J. Miller Brianna Hildebrand Jack Kesy Stefan Kapičić Music by Tyler Bates Cinematography Jonathan Sela Edited by Craig
Alpert Elísabet Ronaldsdóttir Production company Marvel Entertainment The Donners ' Company Genre Films Distributed by 20th Century Fox Release date May 18 ,
2018 ( 2018 - 05 - 18 ) ( United States ) Country United States Language English Deadpool 2 is an upcoming American superhero film based on the Marvel Comics
character Deadpool , distributed by 20th Century Fox . It is intended to be the eleventh installment in the X-Men film series , and a sequel to the 2016 film
Deadpool .
</item 7>

<item 8>
Deadpool 2
Retrieved December 16 , 2017 . External links Official website Deadpool 2 on IMDb Deadpool Fabian Nicieza Rob Liefeld Supporting characters Agent X Avengers
Blind Al Bob , Agent of Hydra Sandi Brandenberg Cable Copycat Death Domino Emrys Killebrew Negasonic Teenage Warhead Outlaw Shiklah Siryn Spider - Man Weasel
Wolverine X-Men Antagonists Ajax Black Box Black Swan Black Talon Black Tom Cassidy Bullseye Doctor Bong Dracula Hit - Monkey Flag - Smasher Juggernaut Madcap
Sabretooth Slayback Taskmaster T - Ray Thanos Trapster Typhoid Mary Publications Cable & Deadpool Mrs. Deadpool and the Howling Commandos Wolverine and Deadpool
In other media Deadpool ( video game ) Deadpool ( film ) accolades box office records soundtrack No Good Deed Deadpool 2 Related articles 5 Ronin Gwenpool Mercs
for Money X-Force Deathstroke X-Men in other media Films X-Men X2 X-Men : The Last Stand soundtrack X-Men Origins : Wolverine X-Men : First Class The Wolverine
X-Men : Days of Future Past Deadpool soundtrack X-Men : Apocalypse Logan Deadpool 2 X-Men : Dark Phoenix The New Mutants Development of Gambit Characters
</item 8>

<item 9>
Deadpool 2
By April 26 , opening weekend industry projections had reached upwards of $150 million . Sequel By November 2016 , with development underway on Deadpool 2 , Fox
was also planning Deadpool 3 , which was said to include the team X-Force . With the confirmation that Leitch would direct Deadpool 2 , it was revealed that Fox
was looking for a separate filmmaker to direct Deadpool 3 . In March 2017 , Reese clarified that though Deadpool 2 sets - up the X-Force team , a future film
focused on the team would be separate from Deadpool 3 , `` so I think we 'll be able to take two paths . ( X-Force ) is where we 're launching something bigger
, but then ( Deadpool 3 is ) where we 're contracting and staying personal and small . '' After the proposed acquisition of 21st Century Fox by Disney was
announced in December 2017 , Disney CEO Bob Iger said that Deadpool would be integrated with the Marvel Cinematic Universe under Disney , and that the company
would be willing to make future R - rated Deadpool films `` as long as we let the audiences know what 's coming '' .
</item 9>

<item 10>
Deadpool 2
During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident . Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 .
A sequel , Deadpool 3 , is in development . Contents ( hide ) 1 Premise 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 4
Music 5 Release 5.1 Marketing 6 Box office projection 7 Sequel 8 References 9 External links Premise Deadpool forms a team of mutants called the X-Force to
protect young mutant Russell from the time - traveling soldier Cable . Cast Ryan Reynolds as Wade Wilson / Deadpool : A wisecracking mercenary with accelerated
healing but severe scarring over his body after undergoing an experimental regenerative mutation . He forms the X-Force , a team of mutants . Josh Brolin as
Nathan Summers / Cable : A time travelling cybernetic mutant soldier , `` in many ways the opposite of Deadpool '' .
</item 10>
=== END ITEM id=c1f98d3d44cfd558 ===

=== ITEM id=20a66e4694d5cd22 ===
Gold sentences and facts:
Sentence 0: A subcutaneous injection is administered as a bolus into the subcutis , the layer of skin directly below the dermis and epidermis , collectively referred to as the cutis . Subcutaneous injections are highly effective in administering vaccines and medications such as insulin , morphine , diacetylmorphine and goserelin . Subcutaneous , as opposed to intravenous , injection of recreational drugs is referred to as `` skin popping '' . Subcutaneous administration may be abbreviated as SC , SQ , sub-cu , sub-Q , SubQ , or subcut . Subcut is the preferred abbreviation for patient safety .
  Fact 0.0: A subcutaneous injection is administered as a bolus into the subcutis.
  Fact 0.1: The subcutis is the layer of skin directly below the dermis and epidermis.
  Fact 0.2: The dermis and epidermis are collectively referred to as the cutis.
  Fact 0.3: Subcutaneous injections are highly effective in administering vaccines.
  Fact 0.4: Subcutaneous injections are highly effective in administering medications such as insulin, morphine, diacetylmorphine and goserelin.
  Fact 0.5: Subcutaneous injection of recreational drugs, as opposed to intravenous injection, is referred to as 'skin popping'.
  Fact 0.6: Subcutaneous administration may be abbreviated as SC, SQ, sub-cu, sub-Q, SubQ, or subcut.
  Fact 0.7: Subcut is the preferred abbreviation for patient safety.

Retrieved items:
<item 1>
Subcutaneous injection
musculoskeletal Intravenous Intracardiac Intramuscular Intraosseous Intraperitoneal Nanocell injection Patient - Controlled Analgesia pump PIC line WikiProject
Pharmacy portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=Subcutaneous_injection&oldid=827949994 '' Categories : Dosage forms Routes of
administration Injection ( medicine ) Talk Contents About Wikipedia Dansk Deutsch Español فارسی Français Italiano Nederlands Norsk Polski Português Slovenščina
Türkçe Українська Tiếng Việt 6 more Edit links This page was last edited on 27 February 2018 , at 18 : 16 . Text is available under the Creative Commons
Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Subcutaneous injection
otologic , nasal Nasal spray Ear drops Eye drops Ointment Hydrogel Nanosphere suspension Insufflation Mucoadhesive microdisc ( microsphere tablet ) Urogenital
Ointment Pessary ( vaginal suppository ) Vaginal ring Vaginal douche Intrauterine device ( IUD ) Extra-amniotic infusion Intravesical infusion Rectal ( enteral
) Ointment Suppository Enema Solution Hydrogel Murphy drip Nutrient enema Dermal Ointment Topical cream Topical gel Liniment Paste Film DMSO drug solution
Electrophoretic dermal delivery system Hydrogel Liposomes Transfersome vesicles Cream Lotion Lip balm Medicated shampoo Dermal patch Transdermal patch Contact (
rubbed into break in the skin ) Transdermal spray Jet injector Injection , infusion ( into tissue / blood ) Skin Intradermal Subcutaneous Transdermal implant
Organs Intracavernous Intravitreal Intra-articular injection Transscleral Central nervous system Intracerebral Intrathecal Epidural Circulatory ,
</item 2>

<item 3>
Subcutaneous injection
It is slower than intramuscular injections but still faster than intradermal injections . Contents ( hide ) 1 Injection sites 2 Equipment 3 Procedure 4
Subcutaneous insulin injections in diabetes mellitus 5 See also 6 References Injection sites ( edit ) Subcutaneous injection sites Sites include , The outer
area of the upper arm . The abdomen , from the rib margin to the iliac crest and avoiding a 2 - inch circle around the navel . This has the fastest rate of
absorption among the sites . The front of the thigh , midway to the outer side , 4 inches below the top of the thigh to 4 inches above the knee . This has a
slower rate of absorption than the upper arm . The upper back . The upper area of the buttock , just behind the hip bone . This has the slowest rate of
absorption among the sites . Equipment ( edit ) A 25 to 31 gauge thick , 3 / 8 '' to 1 '' long needle can be used . The size is determined by the amount of
subcutaneous tissue present , which is based on patient build .
</item 3>

<item 4>
Subcutaneous injection
Subcutaneous injection - wikipedia Subcutaneous injection Jump to : navigation , search `` Subcut '' redirects here . For the song by Grand Mixer DXT featuring
Bill Laswell , see Aftermathematics . Play media 3D animation of a subcutaneous injection A subcutaneous injection is administered as a bolus into the subcutis
, the layer of skin directly below the dermis and epidermis , collectively referred to as the cutis . Subcutaneous injections are highly effective in
administering vaccines and medications such as insulin , morphine , diacetylmorphine and goserelin . Subcutaneous , as opposed to intravenous , injection of
recreational drugs is referred to as `` skin popping '' . Subcutaneous administration may be abbreviated as SC , SQ , sub-cu , sub-Q , SubQ , or subcut . Subcut
is the preferred abbreviation for patient safety . Subcutaneous tissue has few blood vessels and so drugs injected here are for slow , sustained rates of
absorption . It is slower than intramuscular injections but still faster than intradermal injections .
</item 4>

<item 5>
Serratus anterior muscle
The muscle is inserted along the medial border of the scapula between the superior and inferior angles along with being inserted along the thoracic vertebrae .
The muscle is divided into three named parts depending on their points of insertions : the serratus anterior superior is inserted near the superior angle the
serratus anterior intermediate is inserted along the medial border the serratus anterior inferior is inserted near the inferior angle . Relations ( edit ) The
serratus anterior lies deep to the subscapularis , from which it is separated by the subscapularis ( supraserratus ) bursa . It is separated from the rib by the
scapulothoracic ( infraserratus ) bursa . Nerve supply ( edit ) The serratus anterior is innervated by the long thoracic nerve ( Nerve of Bell ) , a branch of
the brachial plexus . The long thoracic nerve travels inferiorly on the surface of the serratus . The nerve is especially vulnerable during certain types of
surgery ( for example , during lymph node clearance from the axilla ( e.g.
</item 5>

<item 6>
Subcutaneous injection
The injection should be given under the skin , into the fat layer . See also ( edit ) Intramuscular injection Intravenous injection Intradermal injection
References ( edit ) Jump up ^ `` subcutaneous injection '' at Dorland 's Medical Dictionary Jump up ^ `` ISMP 's List of Error - Prone Abbreviations , Symbols ,
and Dose Designations '' ( PDF ) . www.ismp.org. 2013 . Retrieved 13 May 2013 . ^ Jump up to : Taylor , C.R. , Lillis , C. , LeMone , P. , Lynn , P. ( 2011 )
Fundamentals of nursing : The art and science of nursing care . Philadelphia : Lippincott Williams & Wilkins , page 749 . Jump up ^ `` Insulin Administration ''
. Diabetes Care . 25 ( suppl 1 ) : s112 -- s115 . January 2002 . doi : 10.2337 / diacare. 25.2007. s112 . ( hide ) Routes of administration ,
</item 6>

<item 7>
Glenoid cavity
edu Anatomy figure : 03 : 02 - 07 at Human Anatomy Online , SUNY Downstate Medical Center Mechanics of Glenohumeral Instability at University of Washington
Department of Orthopaedics ( hide ) Bones of the arm Shoulder girdle , clavicle conoid tubercle trapezoid line costal tuberosity subclavian groove Scapula
fossae ( subscapular , supraspinatous , infraspinatous ) notches ( suprascapular , great scapular ) glenoid cavity tubercles ( infraglenoid , supraglenoid )
spine of scapula acromion coracoid process angles ( superior , inferior , lateral ) Humerus upper extremity : necks ( anatomical , surgical ) tubercles (
greater , lesser ) bicipital groove body : radial sulcus deltoid tuberosity lower extremity : capitulum trochlea epicondyles ( lateral , medial ) supracondylar
ridges ( lateral , medial ) fossae ( radial , coronoid , olecranon ) Forearm Radius near elbow ( head , tuberosity ) near wrist ( ulnar notch , styloid process
,
</item 7>

<item 8>
Subcutaneous injection
The 3 / 8 '' and 5 / 8 '' needles are most commonly used . Usually , no more than 1 mL of solution is given , compared to intradermal injections , where no more
than 0.5 mL is usually given . Procedure ( edit ) Subcutaneous injections are inserted at 45 to 90 degree angles , depending on amount of subcutaneous tissue
present and length of needle - a shorter , 3 / 8 '' needle is usually inserted 90 degrees and a 5 / 8 '' needle is usually inserted at 45 degrees . Medication
is administered slowly , about 10 seconds / milliliter . Subcutaneous insulin injections in diabetes mellitus ( edit ) An insulin pump with a subcutaneous
injection site . A person with insulin - dependent ( either type 1 or type 2 ) diabetes mellitus typically injects insulin subcutaneously . The injection should
be given under the skin , into the fat layer .
</item 8>

<item 9>
Glenoid cavity
Glenoid cavity - wikipedia Glenoid cavity Jump to : navigation , search Glenoid cavity Costal surface of left scapula . Glenoid cavity shown in red . Glenoid
cavity shown in red . This cavity articulates with the head of the humerus . Details Identifiers Latin cavitas glenoidalis , fossa glenoidalis Dorlands /
Elsevier c_16 / 12220465 TA A02. 4.01. 019 FMA 23275 Anatomical terms of bone ( edit on Wikidata ) The glenoid cavity or glenoid fossa of scapula is a part of
the shoulder . It is a shallow , pyriform articular surface , which is located on the lateral angle of the scapula . It is directed laterally and forward and
articulates with the head of the humerus ; it is broader below than above and its vertical diameter is the longest . This cavity forms the glenohumeral joint
along with the humerus . This type of joint is classified as a synovial , ball and socket joint .
</item 9>

<item 10>
Subcutaneous injection
25.2007. s112 . ( hide ) Routes of administration , dosage forms Oral Digestive tract ( enteral ) Solids Pill Tablet Capsule Pastille Time release technology
Osmotic delivery system ( OROS ) Liquids Decoction Elixir Electuary Emulsion Extended - release syrup Effervescent powder or tablet Herbal tea Hydrogel
Molecular encapsulation Powder Softgel Solution Suspension Syrup Syrup Concentrate for dilution and / or addition of carbonated water Tincture Buccal (
sublabial ) , sublingual Solids Orally disintegrating tablet ( ODT ) Film Lollipop Sublingual drops Lozenges Effervescent buccal tablet Chewing gum Liquids
Mouthwash Toothpaste Ointment Oral spray Respiratory tract Solids Smoking device Dry - powder inhaler ( DPI ) 0 0 Liquids Anaesthetic vaporizer Vaporizer
Nebulizer Metered - dose inhaler ( MDI ) Gas Oxygen mask and Nasal cannula Oxygen concentrator Anaesthetic machine Relative analgesia machine Ophthalmic ,
otologic ,
</item 10>
=== END ITEM id=20a66e4694d5cd22 ===
