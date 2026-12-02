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

=== ITEM id=5253c78eeff366f5 ===
Gold sentences and facts:
Sentence 0: The coastline of the island consists of a combination of long beaches , dunes , red sandstone cliffs , salt water marshes and numerous bays and harbours . The beaches , dunes and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration which oxidizes upon exposure to the air . The geological properties of a white silica sand found at Basin Head are unique in the province ; the sand grains cause a scrubbing noise as they rub against each other when walked on . Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours . The magnificent sand dunes at Greenwich are of particular significance . The shifting , parabolic dune system is home to a variety of birds and rare plants and is also a site of significant archeological interest .
  Fact 0.0: The coastline of the island consists of a combination of long beaches, dunes, red sandstone cliffs, salt water marshes, and numerous bays and harbours.
  Fact 0.1: The beaches, dunes, and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration.
  Fact 0.2: That iron concentration oxidizes upon exposure to air.
  Fact 0.3: The geological properties of a white silica sand found at Basin Head are unique in the province.
  Fact 0.4: The sand grains at Basin Head cause a scrubbing noise as they rub against each other when walked on.
  Fact 0.5: Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours.
  Fact 0.6: The magnificent sand dunes at Greenwich are of particular significance.
  Fact 0.7: The shifting, parabolic dune system at Greenwich is home to a variety of birds and rare plants.
  Fact 0.8: The shifting, parabolic dune system at Greenwich is also a site of significant archeological interest.

Retrieved items:
<item 1>
Sahara
e Leili Dasht - e Loot Dasht - e Margo Dasht - e Naomid Gurbantünggüt Gobi Hami Indus Valley Judaean Karakum Katpana Kharan Kumtag Kyzylkum Lop Maranjab
Muyunkum Nefud Negev Polond Ordos Qaidam Ramlat al - Sab'atayn Rub ' al Khali Russian Arctic Registan Saryesik - Atyrau Syrian Taklamakan Tengger Thal Thar
Ustyurt Plateau Wahiba Sands Australia Gibson Great Sandy Great Victoria Little Sandy Nullarbor Plain Painted Pedirka Simpson Strzelecki Sturt 's Stony Tanami
Tirari Europe Accona Bardenas Reales Błędów Cabo de Gata Deliblatska Peščara Hálendi Monegros Oleshky Oltenian Sahara Ryn Stranja Tabernas North America Alvord
Amargosa Baja California Black Rock Carcross Carson Channeled scablands Chihuahuan Colorado Escalante Forty Mile Gran Desierto de Altar Great Basin Great Salt
Lake Great Sandy Jornada del Muerto
</item 1>

<item 2>
Sub-Saharan Africa
Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic Archipelago Finnmark
Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and seas Arctic Ocean
Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea Laptev Sea Lincoln Sea Prince Gustav Adolf Sea
Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea Archipelago Sea Argentine Sea Baffin Bay Balearic Sea
Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea Bothnian Sea Caribbean Sea Celtic Sea English Channel Foxe Basin Greenland Sea
Gulf of Bothnia Gulf of Finland Gulf of Lion Gulf of Guinea Gulf of Maine Gulf of Mexico Gulf of Saint Lawrence Gulf of Sidra Gulf of Venezuela Hudson Bay
Ionian Sea Irish Sea Irminger Sea James Bay Labrador Sea Levantine Sea Libyan Sea Ligurian Sea Marmara Sea Mediterranean Sea Myrtoan Sea North Sea Norwegian Sea
Sargasso Sea Sea of Åland Sea of
</item 2>

<item 3>
Sahara
Gran Desierto de Altar Great Basin Great Salt Lake Great Sandy Jornada del Muerto Kaʻū Lechuguilla Mojave North American Arctic Owyhee Painted Desert Red Desert
Sevier Smoke Creek Sonoran Tonopah Desert Tule ( Arizona ) Tule ( Nevada ) Yp Yuha Yuma South America Atacama La Guajira Los Médanos de Coro Monte Patagonian
Sechura Tatacoa Zealandia Rangipo Desert Polar Regions Antarctica Arctic Greenland North American Arctic Russian Arctic Project Commons Regions of Africa
Central Africa Guinea region Gulf of Guinea Cape Lopez Mayombe Igboland Mbaise Maputaland Pool Malebo Congo Basin Chad Basin Congolese rainforests Ouaddaï
highlands Ennedi Plateau East Africa African Great Lakes Albertine Rift East African Rift Great Rift Valley Gregory Rift Rift Valley lakes Swahili coast Virunga
Mountains Zanj Horn of Africa Afar Triangle Al - Habash Barbara Danakil Alps Danakil Desert Ethiopian Highlands Gulf of Aden Gulf of Tadjoura Indian Ocean
islands Comoros Islands North Africa Maghreb Barbary Coast Bashmur Ancient Libya Atlas Mountains Nile Valley Cataracts of the Nile Darfur Gulf of Aqaba Lower
</item 3>

<item 4>
Geography of Prince Edward Island
Geography of Prince Edward Island - wikipedia Geography of Prince Edward Island Jump to : navigation , search This article contains wording that promotes the
subject in a subjective manner without imparting real information . Please remove or replace such wording and instead of making proclamations about a subject 's
importance , use facts and attribution to demonstrate that importance . ( August 2017 ) ( Learn how and when to remove this template message ) Prince Edward
Island The coast of Prince Edward Island around Cavendish Geography Location Gulf of Saint Lawrence Area 5,683.91 km ( 2,194.57 sq mi ) Highest elevation 152 m
( 499 ft ) Administration Canada Province Prince Edward Island Largest settlement Charlottetown ( pop . 32,174 ) Demographics Population 139,407 ( 2008 ) Pop .
</item 4>

<item 5>
Geography of Prince Edward Island
The geological properties of a white silica sand found at Basin Head are unique in the province ; the sand grains cause a scrubbing noise as they rub against
each other when walked on . Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours . The magnificent
sand dunes at Greenwich are of particular significance . The shifting , parabolic dune system is home to a variety of birds and rare plants and is also a site
of significant archeological interest .
</item 5>

<item 6>
List of cities in the Americas by year of foundation
Louis Missouri United States 1764 Charlottetown Prince Edward Island Canada 1764 Pointe - à - Pitre Grand Terre Guadeloupe 1765 Port Elizabeth Grenadines Saint
Vincent and the Grenadines 1765 Portsmouth Saint John Dominica 1767 Ceará - Mirim Rio Grande do Norte Brazil 1767 Araioses Maranhão Brazil 1769 Elizabethton
Tennessee United States 1769 Falmouth Trelawny Jamaica 1769 San Diego California United States Grew from Presidio of San Diego 1769 Lapa Paraná Brazil 1770
Monterey California United States Grew from Presidio of Monterey . Original capital of California ( 16 ) 1770 Araxá Minas Gerais Brazil 1771 Calvillo
Aguascalientes Mexico 1772 Porto Alegre Rio Grande do Sul Brazil 1775 Tucson Arizona United States 1774 Castro Paraná Brazil 1775 Lexington Kentucky United
States 1775 Boonesborough Kentucky United States Grew from Fort Boonesborough , built by pioneer Daniel Boone .
</item 6>

<item 7>
Dead Sea
Basin High Desert Monterey Peninsula Upper Peninsula of Michigan Lower Peninsula of Michigan Virginia Peninsula Keweenaw Peninsula Middle Peninsula Delmarva
Peninsula Alaska Peninsula Kenai Peninsula Niagara Peninsula Beringia Belt regions Bible Belt Black Belt Corn Belt Cotton Belt Frost Belt Rice Belt Rust Belt
Sun Belt Snow Belt Latin Northern Mexico Baja California Peninsula Gulf of California Colorado River Delta Gulf of Mexico Soconusco Tierra Caliente La Mixteca
La Huasteca Bajío Valley of Mexico Mezquital Valley Sierra Madre de Oaxaca Yucatán Peninsula Basin and Range Province Western Caribbean Zone Isthmus of Panama
Gulf of Panama Pearl Islands Azuero Peninsula Mosquito Coast West Indies Antilles Greater Antilles Lesser Antilles Leeward Leeward Antilles Windward Lucayan
Archipelago Southern Caribbean Aridoamerica Mesoamerica Oasisamerica Northern Middle Anglo Latin French Hispanic American Cordillera Ring of Fire LAC Regions of
Oceania Australasia Gulf of Carpentaria New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula New
Zealand South Island North Island Coromandel Peninsula Zealandia New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf Australia Capital Country
</item 7>

<item 8>
Anne (TV series)
Casting ( edit ) Approximately 1800 girls on three continents auditioned for the role of Anne Shirley . Amybeth McNulty was chosen for her ability to deliver
dialogue which is `` incredibly thick and dynamic and beautiful '' , according to Miranda de Pencier . Walley - Beckett describes her as at once `` luminous ,
'' transparent , smart , soulful and emotional . Filming locations ( edit ) The series is filmed partially in Prince Edward Island as well as locations in
Southern Ontario ( including Millbrook and Caledon ) . Music ( edit ) The opening theme is the song `` Ahead by a Century '' performed and originally composed
by Canadian band The Tragically Hip . Themes ( edit ) Moira Walley - Beckett had this to say about her treatment , which is darker than the previous productions
: `` In this day and age , themes of identity , prejudice , bullying , being an outsider , searching for a way to be accepted and how to belong are entirely
topical and super relevant , and those are themes that are built into the story of ' Anne . '
</item 8>

<item 9>
Geography of Prince Edward Island
32,174 ) Demographics Population 139,407 ( 2008 ) Pop . density 24.53 / km ( 63.53 / sq mi ) Ethnic groups Scottish ( 38.0 % ) , English ( 28.7 % ) , Irish (
27.9 % ) , French ( 21.3 % ) , German ( 4.0 % ) , and Dutch ( 3.1 % ) Prince Edward Island 's geography is mostly pastoral with red soil , white sand , and
scattered communities . Known as the `` Garden of the Gulf '' , the island is located in the Gulf of Saint Lawrence north of Nova Scotia and east of New
Brunswick , with which it forms the Northumberland Strait . PEI consists of the capital city Charlottetown , as well as urban towns Cornwall and Stratford and a
developing urban fringe . A smaller urban area surrounds Summerside Harbor , situated on the southern shore 40 kilometers west of Charlottetown Harbor , and
consists primarily of the city of Summerside . As with all natural harbors on the island , Charlottetown and Summerside harbors are created by rias .
</item 9>

<item 10>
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
</item 10>

<item 11>
Sub-Saharan Africa
European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain Little Hungarian Plain Eastern Slovak Lowland Regions
of North America Northern Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada Atlantic Canada The Maritimes French Canada English
Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser 's Triangle Canadian Shield Interior Alaska - Yukon
lowland taiga Newfoundland ( island ) Vancouver Island Gulf Islands Strait of Georgia Canadian Arctic Archipelago Labrador Peninsula Gaspé Peninsula Avalon
Peninsula Bay de Verde Peninsula Brodeur Peninsula Melville Peninsula Bruce Peninsula Banks Peninsula ( Nunavut ) Cook Peninsula Gulf of Boothia Georgian Bay
Hudson Bay James Bay Greenland Pacific Northwest Inland Northwest Northeast New England Mid-Atlantic Commonwealth West Midwest Upper Midwest Mountain States
Intermountain West Basin and Range Province Oregon Trail Mormon Corridor Calumet Region Southwest Old Southwest Llano Estacado Central United States Tallgrass
prairie South South Central Deep South Upland South Four Corners East Coast West Coast Gulf Coast Third Coast Coastal states Eastern United States Appalachia
Trans - Mississippi Great North Woods Great Plains Interior Plains Great Lakes Great Basin Great Basin Desert Acadia Ozarks Ark - La - Tex
</item 11>

<item 12>
Geography of Prince Edward Island
( See also a list of communities in Prince Edward Island . ) The island 's landscape is pastoral : rolling hills , pristine forests , white sand beaches , ocean
coves and the famous red soil have given Prince Edward Island a reputation as a province of outstanding natural beauty . A number of laws have been passed by
the provincial government to attempt to preserve the landscape through regulation , although the lack of consistent enforcement and absence of province - wide
zoning and land - use planning has resulted in some aesthetically displeasing development in recent years . The island 's lush landscape has had a strong
bearing not only on its economy but also its culture . Author Lucy Maud Montgomery drew inspiration from the land during the late Victorian Era for the setting
of her classic novel Anne of Green Gables . Today , many of the same qualities that Montgomery and others found in the Island are enjoyed by tourists who visit
during all seasons . They enjoy a variety of leisure activities , including beaches , various golf courses , eco-tourism adventures , and simply touring the
countryside and enjoying cultural events in local communities around the island .
</item 12>

<item 13>
Governor-General of India
Governors - General of India ( 1833 -- 1858 ) Bentinck Metcalfe Auckland Ellenborough Bird Hardinge Dalhousie Canning Governors - General and Viceroys of India
( 1858 -- 1947 ) Canning Elgin Napier Denison Lawrence Mayo Strachey Napier Northbrook Lytton Ripon Dufferin Lansdowne Elgin Curzon Minto Penshurst Chelmsford
Reading Irwin Willingdon Wavell Mountbatten Governors - General of the Union of India ( 1947 -- 1950 ) Mountbatten Rajagopalachari Representatives of the
monarch in Commonwealth realms and Dominions National Counsellors of State United Kingdom Governors - general Antigua and Barbuda Australia Bahamas Barbados
Belize Canada Grenada Jamaica New Zealand Papua New Guinea Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Solomon Islands Tuvalu
Sub-national Australia Governors New South Wales Queensland South Australia Tasmania Victoria Western Australia Administrator Northern Territory Canada
Lieutenant governors Alberta British Columbia Manitoba New Brunswick Newfoundland Nova Scotia Ontario Prince Edward Island Quebec Saskatchewan Realm of New
Zealand Governor - general Niue , New Zealand Queen 's Representative Cook Islands Administrator Tokelau United Kingdom Lords lieutenant England ,
</item 13>

<item 14>
God Save the Queen
Edward 's Crown Royal cypher Postage stamps : Victoria , Edward VII , Edward VIII , George VI , Elizabeth II Royal anthem Loyal toast Victoria Day Queen 's
Birthday Accession Day Jubilees : Golden Jubilee of Victoria , Diamond Jubilee of Victoria , Silver Jubilee of Elizabeth II , Golden Jubilee of Elizabeth II ,
Diamond Jubilee of Elizabeth II Monuments Eponyms Royal prefix Royal patronage Awards : federal , provincial , Alberta , Manitoba , New Brunswick , Ontario ,
Saskatchewan Royal Swans VIAF : 186706449 LCCN : n82039934 GND : 4531996 - 0 BNF : cb14797947m ( data ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=God_Save_the_Queen&oldid=838438013 '' Categories : Australian patriotic songs British monarchy British patriotic
songs Canadian anthems New Zealand patriotic songs English Christian hymns Monarchy in Australia Monarchy in Canada Monarchy in New Zealand British anthems
National symbols of Anguilla National symbols of England National symbols of New Zealand National symbols of Northern Ireland National symbols of Scotland
National symbols of Wales National symbols of the United Kingdom Patriotic songs Rangers F.C. songs Royal anthems
</item 14>

<item 15>
Anne (TV series)
CBC News . Retrieved 4 June 2017 . ^ Jump up to : Ahearn , Victoria ( March 16 , 2017 ) . `` VIDEO : CBC 's ' Anne ' shows darker past of ' accidental feminist
' from Green Gables '' . Chronicle Herald . Canadian Press . Retrieved 4 June 2017 . Jump up ^ `` CBC - TV and Netflix renew Anne series for 2nd season :
Episodes will be written by team of female writers '' . CBC News Prince Edward Island . Canadian Press . 3 August 2017 . Retrieved 5 August 2017 . Jump up ^
Anderson , Lance ( 8 November 2016 ) . `` New series based on Anne of Green Gables filmed in Millbrook on Tuesday - MyKawartha.com '' . Jump up ^ Fraser , Sara
( November 28 , 2016 ) . `` Behind the scenes on the newest Anne of Green Gables series '' . CBC News . Retrieved April 4 , 2017 . Jump up ^ `` Get Red - dy !
</item 15>

<item 16>
Geography of Prince Edward Island
The highest point of land is located at Springton in Queens County ( 152 metres or 499 feet above sea level ) . Contents ( hide ) 1 Communities 2 Coastline 3
See also 4 References 5 External links Communities ( edit ) The smaller rural communities as well as the towns and villages throughout the province proudly
retain a slower - paced , old world flavor , something that factors heavily into Prince Edward Island 's popularity as a destination for relaxation . Most rural
communities on Prince Edward Island are based on small - scale agriculture , given that the size of farm properties is quite small when compared with other
areas in Canada . There is an increasing amount of industrial farming as older farm properties are consolidated and modernized . Coastline ( edit ) The
coastline of the island consists of a combination of long beaches , dunes , red sandstone cliffs , salt water marshes and numerous bays and harbours . The
beaches , dunes and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration which oxidizes upon exposure to the air .
</item 16>

<item 17>
Ring of Fire
Donbass Sloboda Ukraine Sambia Peninsula Amber Coast Curonian Spit Izyum Trail Lithuania Minor Nemunas Delta Baltic Baltic Sea Vyborg Bay Karelia East Karelia
Karelian Isthmus Lokhaniemi Southeastern Balkans Aegean Islands Gulf of Chania North Caucasus Greater Caucasus Kabardia European Russia Southern Russia Central
Baltic Baltic Sea Alpine states Alpide belt Mitteleuropa Visegrád Group West Benelux Low Countries Northwest British Isles English Channel Channel Islands
Cotentin Peninsula Normandy Brittany Gulf of Lion Iberia Al - Andalus Baetic System Pyrenees Alpide belt South Italian Peninsula Insular Italy Tuscan
Archipelago Aegadian Islands Iberia Al - Andalus Baetic System Gibraltar Arc Southeastern Mediterranean Crimea Alpide belt Germanic Celtic Slavic countries
Uralic European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain Little Hungarian Plain Eastern Slovak Lowland
Regions of North America Canada Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada Atlantic Canada The Maritimes French Canada
English Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser 's Triangle Canadian Shield Interior
</item 17>

<item 18>
Geography of Prince Edward Island
See also ( edit ) Geography of Canada portal List of parks in Prince Edward Island List of islands of Prince Edward Island References ( edit ) External links (
edit ) Geography of the provinces and territories of Canada National Geography of Canada Centre of Canada Provinces British Columbia Alberta Saskatchewan
Manitoba Ontario Quebec New Brunswick Nova Scotia Prince Edward Island Newfoundland and Labrador Territories Yukon Northwest Territories Nunavut See also
Regions of Canada Islands Rivers Lakes Mountains National Parks Volcanoes Portal WikiProject Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Geography_of_Prince_Edward_Island&oldid=835998214 '' Categories : Geography of Prince Edward Island Hidden categories
: Articles with peacock terms from August 2017 All articles with peacock terms Talk Contents About Wikipedia Français Edit links This page was last edited on 12
April 2018 , at 01 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you
agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About
Wikipedia
</item 18>

<item 19>
Dead Sea
Northwest British Isles English Channel Channel Islands Cotentin Peninsula Normandy Brittany Gulf of Lion Iberia Al - Andalus Baetic System Pyrenees Alpide belt
South Italian Peninsula Insular Italy Tuscan Archipelago Aegadian Islands Iberia Al - Andalus Baetic System Gibraltar Arc Southeastern Mediterranean Crimea
Alpide belt Germanic Celtic Slavic countries Uralic European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain
Little Hungarian Plain Eastern Slovak Lowland Regions of North America Northern Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada
Atlantic Canada The Maritimes French Canada English Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser
's Triangle Canadian Shield Interior Alaska - Yukon lowland taiga Newfoundland ( island ) Vancouver Island Gulf Islands Strait of Georgia Canadian Arctic
Archipelago Labrador Peninsula Gaspé Peninsula Avalon Peninsula Bay de Verde Peninsula Brodeur Peninsula Melville Peninsula Bruce Peninsula Banks Peninsula (
Nunavut ) Cook Peninsula Gulf of Boothia Georgian Bay Hudson Bay James Bay Greenland Pacific Northwest Inland Northwest Northeast New England Mid-Atlantic
Commonwealth West Midwest Upper Midwest Mountain States Intermountain West Basin and Range Province Oregon Trail
</item 19>

<item 20>
Dead Sea
Mid-Atlantic Commonwealth West Midwest Upper Midwest Mountain States Intermountain West Basin and Range Province Oregon Trail Mormon Corridor Calumet Region
Southwest Old Southwest Llano Estacado Central United States Tallgrass prairie South South Central Deep South Upland South Four Corners East Coast West Coast
Gulf Coast Third Coast Coastal states Eastern United States Appalachia Trans - Mississippi Great North Woods Great Plains Interior Plains Great Lakes Great
Basin Great Basin Desert Acadia Ozarks Ark - La - Tex Waxhaws Siouxland Twin Tiers Driftless Area Palouse Piedmont Atlantic coastal plain Outer Lands Black Dirt
Region Blackstone Valley Piney Woods Rocky Mountains Mojave Desert The Dakotas The Carolinas Shawnee Hills San Fernando Valley Tornado Alley North Coast Lost
Coast Emerald Triangle San Francisco Bay Area San Francisco Bay North Bay ( San Francisco Bay Area ) East Bay ( San Francisco Bay Area ) Silicon Valley Interior
Alaska - Yukon lowland taiga Gulf of Mexico Lower Colorado River Valley Sacramento -- San Joaquin River Delta Yukon -- Kuskokwim Delta Colville Delta Arkansas
Delta Mobile -- Tensaw River Delta Mississippi Delta Mississippi River Delta Columbia River Estuary Great Basin High Desert Monterey Peninsula Upper Peninsula
of Michigan Lower Peninsula of Michigan Virginia Peninsula Keweenaw Peninsula
</item 20>
=== END ITEM id=5253c78eeff366f5 ===

=== ITEM id=1de3d0641f49efc2 ===
Gold sentences and facts:
Sentence 0: `` Like a Boss '' is a song written and recorded by comedy hip hop troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean version that was produced in both audio and video . In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work .
  Fact 0.0: Like a Boss is a song.
  Fact 0.1: Like a Boss was written and recorded by the comedy hip hop troupe The Lonely Island.
  Fact 0.2: The Lonely Island recorded Like a Boss for their debut studio album Incredibad.
  Fact 0.3: Like a Boss is a parody of the first official single from Slim Thug's first album Already Platinum.
  Fact 0.4: The first official single from Slim Thug's first album Already Platinum is also named Like a Boss.
  Fact 0.5: Like a Boss had multiple versions.
  Fact 0.6: One version of Like a Boss was audio-only and did not have the celebrity interviewer.
  Fact 0.7: Like a Boss had a clean version that was produced in both audio and video.
  Fact 0.8: In 2011 Like a Boss was subject to a lawsuit.
  Fact 0.9: The 2011 lawsuit over Like a Boss was from the producers of the song.
  Fact 0.10: The producers of Like a Boss claimed they never received proper compensation for their work.

Retrieved items:
<item 1>
Industrial and organizational psychology
Managers deal with complexity , while leaders deal with initiating and adapting to change . Managers undertake the tasks of planning , budgeting , organizing ,
staffing , controlling and problem solving . In contrast , leaders undertake the tasks of setting a direction or vision , aligning people to shared goals ,
communicating , and motivating . Approaches to studying leadership in I / O psychology can be broadly classified into three categories : Leader - focused
approaches , contingency - focused approaches , and follower - focused approaches . Leader - focused approaches ( edit ) Leader - focused approaches look to
organizational leaders to determine the characteristics of effective leadership . According to the trait approach , more effective leaders possess certain
traits that less effective leaders lack . More recently , this approach is being used to predict leader emergence . The following traits have been identified as
those that predict leader emergence when there is no formal leader : high intelligence , high needs for dominance , high self - motivation , and socially
perceptive . Another leader - focused approached is the behavioral approach which focuses on the behaviors that distinguish effective from ineffective leaders .
There are two categories of leadership behaviors : ( 1 ) consideration ; and ( 2 ) initiating structure .
</item 1>

<item 2>
Like a Boss
Abby Elliott and Bobby Moynihan can be seen in the video as background dancers . Popularity ( edit ) Prior to the release of the video on Saturday Night Live ,
the term `` Like a Boss '' was not often searched for or used in social context . Though it was indeed searched for prior to the release of the video , the term
clearly spiked at release and peaked on Google in April 2009 , hitting a 100 on the Google Trend chart . It has also become popular on social media sites such
as Twitter Tumblr , and Facebook , where it is a popular hashtag to cite a task completed , goal achieved or successful action that someone is proud of doing .
It has also led to parody videos such as `` Like a Bus '' , where a bus is shown flying through traffic and often bad weather conditions with no regard or
slowing for the bad conditions . On 22 October 2012 , `` Like A Boss '' surpassed 100 million views . The video was featured by The Huffington Post , and TV
Guide . Lawsuit ( edit ) In November 2011 a production team from St. Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic
Records .
</item 2>

<item 3>
Like a Boss
Like a Boss - wikipedia Like a Boss Jump to : navigation , search ( hide ) This article has multiple issues . Please help improve it or discuss these issues on
the talk page . ( Learn how and when to remove these template messages ) This article 's lead section does not adequately summarize key points of its contents .
Please consider expanding the lead to provide an accessible overview of all important aspects of the article . Please discuss this issue on the article 's talk
page . ( January 2015 ) This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed .
</item 3>

<item 4>
Like a Boss
Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic Records . At the root of the suit was the claim that Monique `` Foxx
StarStrukk '' Hines and Aleric `` Rick Tha Rular '' Banks submitted the audio track for `` Like a Boss '' along with the audio track that would become another
hit for The Lonely Island , `` Shy Ronnie '' . The duo claimed that , through a mutual connection in 2008 , they knew Samberg and submitted their tracks for
inclusion in the upcoming debut album , Incredibad . The Lonely Island then recorded their own lyrics on top of the audio track to create the songs . The duo
from StarStrukk productions claimed that they were never compensated properly for their work , both in money and recognition / notoriety . Banks claimed that
originally he signed an agreement giving him a 50 % ownership of the song , given his position as writer and producer . According to his lawsuit , he received a
response from Universal Music Group that gave him only a 25 % interest in `` Like a Boss . ''
</item 4>

<item 5>
Like a Boss
Unsourced material may be challenged and removed . ( February 2011 ) ( Learn how and when to remove this template message ) ( Learn how and when to remove this
template message ) `` Like a Boss '' Song by The Lonely Island featuring Seth Rogen from the album Incredibad Recorded 2008 Genre Comedy hip hop Length 1 : 46
Label Universal Republic Records Songwriter ( s ) Andy Samberg , Akiva Schaffer , Jorma Taccone , A. Banks Producer ( s ) Rick tha Rular Incredibad track
listing `` Shrooms ( skit ) '' ( 9 ) `` Like a Boss '' ( 10 ) `` We Like Sportz '' ( 11 ) `` Like a Boss '' is a song written and recorded by comedy hip hop
troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already
Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean
version that was produced in both audio and video .
</item 5>

<item 6>
Like a Boss
The video ends with the giant fish delivering the final words `` like a boss . '' Video ( edit ) The video features Seth Rogen , recording over the vocals done
by Akiva Schaffer on the single. The video adds additional visuals not included with the words of the song . It ends with Samberg 's tombstone being shown (
which has the epitaph `` He was da Best '' ) , and a skeptical Rogen trying to confirm some of the more bizarre events with Samberg . The `` bomb the Russians
'' part shows Samberg attacking St. Basil 's Cathedral . The video features brief cameo appearances from Saturday Night Live writer John Mulaney as the worker
that Samberg micromanages , Casey Wilson as the woman giving Samberg the memo , Kristen Wiig as Samberg 's office crush Debra , Jason Sudeikis as Samberg 's
boss and Bill Hader as the man on whom Samberg performs fellatio . It also features Jorma Taccone as the man giving him the lawsuit , and Akiva Schaffer selling
him the gun . Abby Elliott and Bobby Moynihan can be seen in the video as background dancers .
</item 6>

<item 7>
Like a Boss
TV Guide.com . Retrieved 23 June 2014 . Jump up ^ Kaufman , Gill . `` ' SNL , ' Andy Samberg Sued By Producers over ' Like A Boss ' - MTV '' . MTV News .
Retrieved 11 July 2014 . External links ( edit ) Beard , Lanford ( November 8 , 2011 ) . `` NBC , Andy Samberg sued for copyright infringement '' .
Entertainment Weekly . Retrieved November 8 , 2011 . Original video : `` Like a Boss '' on YouTube Censored video : `` Like a Boss - Clean Version '' on YouTube
Video and Song Lyrics : `` Like a Boss '' Lonely Island 's Song Page : `` Like a Boss '' ( hide ) The Lonely Island Andy Samberg Akiva Schaffer Jorma Taccone
Discography Studio albums Incredibad Turtleneck & Chain The Wack Album Popstar : Never Stop Never Stopping Singles `` Dick in a Box '' `` Jizz in My Pants '' ``
I 'm on a Boat '' `` I Just Had Sex '' `` The Creep '' `` We 're Back ! ''
</item 7>

<item 8>
Like a Boss
`` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' . The Ripcord . Archived from the original on 11 April 2009 . Retrieved 2014 - 06 - 21 . Jump up ^
`` Google Trends - websearch interest : like a boss - Worldwide , 2004 - present '' . Google Trends . Jump up ^ `` Twitter / search - # likeaboss '' .
Twitter.com . Jump up ^ `` like a boss on Tumblr '' . Tumblr.com . Jump up ^ `` # likeaboss '' . Facebook.com . Jump up ^ `` Like a BUS ! Playlist '' .
Youtube.com . Jump up ^ `` Like A Boss : SNL Digital Short ( VIDEO ) '' . The Huffington Post . 6 May 2009 . Retrieved 2014 - 06 - 23 . Jump up ^ DiNunno , Gina
. `` Today 's News : Our Take - Seth Rogen and Andy Samberg in SNL Digital Short `` Like a Boss '' `` . TV Guide.com . Retrieved 23 June 2014 .
</item 8>

<item 9>
Like a Boss
`` Jack Sparrow '' `` 3 - Way ( The Golden Rule ) '' `` YOLO '' `` Spring Break Anthem '' `` Hugs '' Other songs `` Lazy Sunday '' `` Like a Boss '' `` Cool
Guys Do n't Look at Explosions '' `` Everything Is Awesome '' Film Hot Rod ( 2007 ) Popstar : Never Stop Never Stopping ( 2016 ) Television SNL Digital Shorts
Party Over Here Book Retrieved from `` https://en.wikipedia.org/w/index.php?title=Like_a_Boss&oldid=816720124 '' Categories : The Lonely Island songs 2009
singles Saturday Night Live sketches Comedy rap songs Hidden categories : Wikipedia introduction cleanup from January 2015 All pages needing cleanup Articles
covered by WikiProject Wikify from January 2015 All articles covered by WikiProject Wikify Articles needing additional references from February 2011 All
articles needing additional references Articles with multiple maintenance issues Articles with hAudio microformats Articles needing additional references from
January 2015 Talk Contents About Wikipedia Nederlands Simple English Edit links This page was last edited on 23 December 2017 , at 06 : 20 . Text is available
under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 9>

<item 10>
“Like a Boss” is a 2009 comedy-rap song by The Lonely Island, parodying Slim Thug’s song of the same name. Premiering as an SNL Digital Short, it depicts Andy
Samberg’s middle manager describing increasingly outrageous, often explicit daily activities, each done “like a boss.” The video features Seth Rogen and SNL
cast cameos. It became a popular online catchphrase and passed 100 million views in 2012. In 2011,
</item 10>

<item 11>
Industrial and organizational psychology
For instance , an employee who sabotages another employee 's work may do so because of lax supervision ( environment ) and underlying psychopathology ( person )
that work in concert to result in the counterproductive behavior . There is evidence that an emotional response ( e.g. , anger ) to job stress ( e.g. , unfair
treatment ) can motivate CWBs . The forms of counterproductive behavior with the most empirical examination are ineffective job performance , absenteeism , job
turnover , and accidents . Less common but potentially more detrimental forms of counterproductive behavior have also been investigated including violence and
sexual harassment . Leadership ( edit ) Main article : Leadership In I / O psychology , leadership can be defined as a process of influencing others to agree on
a shared purpose , and to work towards shared objectives . A distinction should be made between leadership and management . Managers process administrative
tasks and organize work environments . Although leaders may be required to undertake managerial duties as well , leaders typically focus on inspiring followers
and creating a shared organizational culture and values . Managers deal with complexity , while leaders deal with initiating and adapting to change .
</item 11>

<item 12>
Like a Boss
Banks , however , claims that he has yet to see any sort of a royalty for the song . Another track from the duo was later featured on the band 's 2011 album
Turtleneck & Chain in the song `` Shy Ronnie 2 : Ronnie & Clyde . '' Censorship ( edit ) This section does not cite any sources . Please help improve this
section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2015 ) ( Learn how and when to remove this
template message ) On the NBC version of this digital short , the part where Andy has a gun in his mouth and whines , `` Oh fuck , man , I ca n't fuckin ' do it
. Shit ! '' had the shot of Andy with the gun in his mouth shortened and redubbed the line to , `` Oh crap , man , I ca n't effin ' do it . Ugh ! ! ''
References ( edit ) Jump up ^ Van Dril , Eric ( 5 April 2009 ) . `` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' .
</item 12>

<item 13>
Contingency-focused leadership theories, dominant over the past 30 years, hold that effectiveness depends on reading situations and adapting behavior. Fiedler
links effectiveness to leader and situational characteristics; Path–Goal theory says leaders help subordinates reach goals by choosing among four styles based
on subordinate and environmental factors. LMX examines leader–subordinate relationships, which can improve performance, satisfaction, and commitment.
Vroom–Yetton–Jago focuses on situationally appropriate decision-making. Other approaches include transformation
</item 13>

<item 14>
Industrial and organizational psychology
Behaviors associated with the category of consideration include showing subordinates they are valued and that the leader cares about them . An example of a
consideration behavior is showing compassion when problems arise in or out of the office . Behaviors associated with the category of initiating structure
include facilitating the task performance of groups . One example of an initiating structure behavior is meeting one - on - one with subordinates to explain
expectations and goals . The final leader - focused approach is power and influence . To be most effective a leader should be able to influence others to behave
in ways that are in line with the organization 's mission and goals . How influential a leader can be depends on their social power or their potential to
influence their subordinates . There are six bases of power : coercive power , reward power , legitimate power , expert power , referent power , and
informational power . A leader can use several different tactics to influence others within an organization . These common tactics include : rational persuasion
, inspirational appeal , consultation , ingratiation , exchange , personal appeal , coalition , legitimating , and pressure .
</item 14>

<item 15>
Like a Boss
The ensuing depression leads to him binge drinking vodka and defecating on Deborah 's desk . The activities Samberg 's character describes become more and more
bizarre , such as calling a sex line , `` cry ( ing ) deeply '' , demanding a refund , attempting suicide with a gun only to back out in fear , vomiting on
Deborah 's desk , jumping out of a window , `` suck ( ing ) a dude 's dick '' , purchasing cocaine , crashing his car , `` suck ( ing ) his own dick , '' eating
chicken strips , castrating himself , blacking out in a sewer , meeting a giant fish which he evidently `` fucks its brains out '' , turning into a jet , ``
bombing the Russians '' , crashing into the sun , and finally dying . Everything described is done `` like a boss . '' It ends with the reviewer trying to
confirm some of the more bizarre events with Samberg , who confirms that he does daily chop off his testicles and die , but denies ever having said he fellates
himself . While Samberg then keeps repeating the words `` I 'm the boss , '' the reviewer leaves the room , understandably annoyed and disgusted .
</item 15>

<item 16>
Like a Boss
In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work . Contents ( hide ) 1
Song 2 Video 3 Popularity 4 Lawsuit 5 Censorship 6 References 7 External links Song ( edit ) `` Like a Boss '' premiered as a Saturday Night Live Digital Short
on April 4 , 2009 . In the song , Andy Samberg is a businessman , evidently in middle management , having a performance review . The reviewer asks him to
describe the things he does in an average day , and does so for the remainder of the song in his trademark aggressive style while repeating the lyric `` like a
boss '' after every activity . He first lists activities which are fairly mundane , such as communicating to bigger bosses in corporate headquarters , approving
memorandums , remembering birthdays , leading a workshop , and promoting synergy . However , the song takes a foul turn after he mentions his female subordinate
Deborah , whom he repeatedly pursues , rejecting him , causing him to `` swallow sadness '' , face a sexual harassment lawsuit and be passed up for a promotion
.
</item 16>

<item 17>
Culture of Australia
The value of mateship is sourced in the difficulty of subduing the land . Unlike other cultures based on a nurturing landscape that they seek to protect from
others , Australian settlers experienced great hardship and had to support each other in order to survive . The battle against the elements led to the nickname
of a member of Australia 's working class being the `` Aussie battler '' . An aspect of the mateship culture on language is that Australians have a propensity
for the diminutive forms of names e.g. Hargrave → Hargie ; Wilkinson → Wilko ; John → Johnno ; David → Davo ; Hogan → Hoges ; James → Jimmy → Jim → Jimbo . This
is a display of affection and acceptance rather than belittlement . One result of the prevalence of the `` mateship '' culture is that Australian society is
stringently anti-hierarchical . Australians are expected to behave with humility and not think of themselves as better than their peers . Any disloyalty to
their `` mates '' is treated harshly , and is known as the tall poppy syndrome , where people who grow greater than their peers are harshly criticised as being
narcissistic , or `` up themselves '' .
</item 17>

<item 18>
Industrial and organizational psychology
The Leader - Member Exchange ( LMX ) Model focuses on how leader -- subordinate relationships develop . Generally speaking , when a subordinate performs well or
when there are positive exchanges between a leader and a subordinate , their relationship is strengthened , performance and job satisfaction are enhanced , and
the subordinate will feel more commitment to the leader and the organization as a whole . Vroom - Yetton - Jago Model focuses on decision making with respect to
a feasibility set which is composed of the situational attributes . In addition to the contingency - focused approaches mentioned , there has been a high degree
of interest paid to three novel approaches that have recently emerged . The first is transformational leadership , which posits that there are certain
leadership traits that inspire subordinates to perform beyond their capabilities . The second is transactional leadership , which is most concerned with keeping
subordinates in - line with deadlines and organizational policy . This type of leader fills more of a managerial role and lacks qualities necessary to inspire
subordinates and induce meaningful change . And the third is authentic leadership which is centered around empathy and a leader 's values or character .
</item 18>

<item 19>
Like a Boss
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 19>

<item 20>
“God Save the Queen” inspired classical works, including a brief quotation in Liszt’s *Freudenfest* overture, concert variations by Servais and Ghys, and a
movement in Onslow’s String Quartet No. 7. Rock versions and references include Family, the Beatles, Madness, Steve Ouimette, and Neil Young with Crazy Horse.
It also appears in *T.U.F.F. Puppy* and a *Team Fortress 2* quote. In 1948
</item 20>
=== END ITEM id=1de3d0641f49efc2 ===

=== ITEM id=aadb9e1809170499 ===
Gold sentences and facts:
Sentence 0:  The pool lies directly south of Lichfield Cathedral and historically has been important to the defence of the Cathedral Close.
  Fact 0.0: The pool lies directly south of Lichfield Cathedral.
  Fact 0.1: The pool has historically been important to the defence of the Cathedral Close.
Sentence 1:  The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.
  Fact 1.0: The Diocese of Lichfield covers all of Staffordshire.
  Fact 1.1: The Diocese of Lichfield covers much of Shropshire.
  Fact 1.2: The Diocese of Lichfield covers part of the Black Country.
  Fact 1.3: The Diocese of Lichfield covers part of the West Midlands.

Retrieved items:
<item 1>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 1>

<item 2>
Ryan's Gig Guide
Ryan's Gig Guide is an independent incisive band friendly gig guide and music magazine based in The Black Country, England and distributed throughout the West
Midlands United Kingdom.

 The printed publication is not just a list of gigs each month, but the finger on the pulse of the Birmingham and the Black Country music scene.
</item 2>

<item 3>
Black Country Living Museum
The Black Country Living Museum (formerly The Black Country Museum) is an open-air museum of rebuilt historic buildings in Dudley in the West Midlands of
England.

 It is located in the centre of the Black Country, 10 miles west of Birmingham.

 The museum occupies 105000 m2 of former industrial land partly reclaimed from a former railway goods yard, disused lime kilns, canal arm and former coal pits.
</item 3>

<item 4>
Tipton
Tipton is a town in the borough of Sandwell, West Midlands, England, with a population of around 38,777 at the 2011 UK Census.

 Tipton is located about halfway between Birmingham and Wolverhampton.

 It is a part of the West Midlands conurbation and is a part of the Black Country.
</item 4>

<item 5>
Minster Pool
Minster Pool is a reservoir located between Bird Street and Dam Street in the heart of the city of Lichfield, Staffordshire in the United Kingdom.

 The pool lies directly south of Lichfield Cathedral and historically has been important to the defence of the Cathedral Close.

 The pool was originally formed in the 11th century when a boggy stream was dammed at its eastern end to drive a mill on Dam Street.

 The pool was used as a mill pond and fishery until 1856 when the mill was demolished; it has since been retained for public amenity.
</item 5>

<item 6>
Walsall
Walsall ( ) is an industrial town in the West Midlands of England.

 It is located 8 miles north-west of the City of Birmingham and 6 miles east of the City of Wolverhampton.

 Historically a part of Staffordshire, Walsall is a component area of the West Midlands conurbation, and part of the Black Country.
</item 6>

<item 7>
Bishop's House, Birmingham
The Bishop's House in Birmingham, England was designed by Augustus Pugin as the residence of Thomas Walsh, the first Roman Catholic Bishop of Birmingham.

 It was situated opposite St Chad's Cathedral, on the corner of Bath Street and Weaman Street in Birmingham City Centre.
</item 7>

<item 8>
Winter Hill (North West England)
Winter Hill is a hill on the border of the boroughs of Chorley, Blackburn with Darwen and Bolton, in North West England.

 It is located on Rivington Moor, Chorley and is 1496 ft high.

 Part of the West Pennine Moors, it is a popular walking area, and has been the site of mining activity, aeroplane disasters and murders.
</item 8>

<item 9>
Black Country Rangers F.C.
Black Country Rangers Football Club is a football club based in Rowley Regis in the West Midlands.

 They are currently members of the West Midlands (Regional) League Premier Division and play at the Beeches in Cradley, groundsharing with Cradley Town.
</item 9>

<item 10>
Dudley Zoo
Dudley Zoological Gardens is a 40 acre zoo located within the grounds of Dudley Castle in the town of Dudley, in the Black Country region of the West Midlands,
England.

 The Zoo opened to the public on 18 May 1937.

 Dudley Zoo is owned and operated by Dudley and West Midlands Zoological Society, founded in 1935 and a registered charity.
</item 10>

<item 11>
2013–14 Midlands football leagues (levels 9–10)
The 2013–14 Midland Football Alliance season was the 20th and final in the history of Midland Football Alliance, a football competition in England.

 The 2013–14 Midland Football Combination season (known as the 2013–14 Athium Midland Football Combination for sponsorship reasons) was the 77th and final in
the history of Midland Football Combination and it was a feeder to the Midland Football Alliance.

 The 2013–14 West Midlands (Regional) League season was the 114th in the history of the West Midlands (Regional) League.

 It was also a feeder league to the Midland Football Alliance.

 At the end of the season the Midland Alliance and the Midland Combination merged to form the Midland Football League.
</item 11>

<item 12>
2012–13 Midlands football leagues (levels 9–10)
The 2012–13 Midland Football Alliance season is the 19th in the history of Midland Football Alliance a football competition in England.

 The 2012–13 Midland Football Combination season (known as the 2012–13 Athium Midland Football Combination for sponsorship reasons) is the 76th in the history
of Midland Football Combination a football competition in England and feeder to the Midland Football Alliance.

 The 2012–13 West Midlands (Regional) League season is the 113th in the history of the West Midlands (Regional) League.

 It is also a feeder league to the Midland Football Alliance.
</item 12>

<item 13>
Brierley Hill
Brierley Hill is a small town and electoral ward of the Dudley Metropolitan Borough, in the West Midlands of England, and is situated approximately 2.5 miles
south of central Dudley and 2 miles north of Stourbridge.

 Part of the Black Country, and in a heavily industrialised area of the Dudley Borough, it has a population of 13,935 at the 2011 census, and is best known for
glass and steel manufacturing, although the industry has declined considerably since the 1970s.

 One of the largest factories in the area was the Round Oak Steelworks, which was closed down and redeveloped in the 1980s to become the Merry Hill Shopping
Centre.

 Brierley Hill was originally in Staffordshire, but is now part of the West Midlands metropolitan county since its creation in 1974.
</item 13>

<item 14>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 14>

<item 15>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 15>

<item 16>
List of railway stations in the West Midlands
This is a list of railway stations within the West Midlands, a metropolitan county in central England which includes the cities of Birmingham, Coventry and
Wolverhampton.

 It includes all railway stations in the West Midlands that currently have regular timetabled train services, as well as certain stations outside the county
which are within the area supported by Transport for West Midlands (TfWM), formerly known as Centro.

 Transport within the West Midlands is subsidised by TfWM, who since 2006 have used the brand name Network West Midlands to demonstrate the 'joined-up' nature
of the regions bus and rail networks.
</item 16>

<item 17>
St Philip's Cathedral, Birmingham
The Cathedral Church of Saint Philip is the Church of England cathedral and the seat of the Bishop of Birmingham.

 Built as a parish church and consecrated in 1715, St Philip's became the cathedral of the newly formed Diocese of Birmingham in 1905.

 St Philip's was built in the early 18th century in the Baroque style by Thomas Archer and is located on Colmore Row, Birmingham, England.

 The cathedral is a Grade I listed building.

 St Philip's is the third smallest cathedral in England after Derby and Chelmsford.
</item 17>

<item 18>
Governance of England
In some cases, such as top-up university tuition fees and foundation hospitals, the votes of Scottish MPs have been crucial in helping pass legislation for
England that the majority of English MPs have opposed.
</item 18>

<item 19>
Bishopston, Swansea
Bishopston (Welsh: Llandeilo Ferwallt ) is a hamlet and community situated on the Gower Peninsula, some 6 mi west south west of the centre of Swansea in South
Wales.

 Forming part of the Bishopston ward of the City and County of Swansea, it is one of the largest villages on Gower.

 Bishopston has its own rugby club, South Gower RFC, and its own primary and comprehensive schools.

 Local beaches include Brandy Cove, Caswell Bay and Pwll Du.

 The electoral ward consists of part or all of the following areas: Barland Common, Caswell, Clyne Common(Rhos-Glyn), Bishopston(Llandeilo-ferwallt),
Manselfield(Maesyfaen),Murton(Morthw) Oldway(Henlôn),in the parliamentary constituency of Gower.

 It is bounded by the Bristol Channel to the south; and the wards of: Pennard to the west; Fairwood(Welsh: Llwynffair) to the north; and Mayals, West
Cross(Crwys Fawr) and Newton(Trenewydd)to the east.
</item 19>

<item 20>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 20>
=== END ITEM id=aadb9e1809170499 ===
