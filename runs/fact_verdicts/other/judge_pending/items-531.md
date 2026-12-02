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

=== ITEM id=93e89c88c19984d1 ===
Gold sentences and facts:
Sentence 0: Stone tools were made from a variety of stones . For example , flint and chert were shaped ( or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell , antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make pottery . Agriculture was developed and certain animals were domesticated as well .
  Fact 0.0: Stone tools were made from a variety of stones.
  Fact 0.1: Flint and chert were shaped, or chipped, for use as cutting tools and weapons.
  Fact 0.2: Basalt and sandstone were used for ground stone tools.
  Fact 0.3: Basalt and sandstone were used for ground stone tools such as quern-stones.
  Fact 0.4: Wood, bone, shell, and antler (deer) were widely used materials.
  Fact 0.5: Other materials were widely used as well.
  Fact 0.6: During the most recent part of the period, sediments such as clay were used to make pottery.
  Fact 0.7: Agriculture was developed.
  Fact 0.8: Certain animals were domesticated.

Retrieved items:
<item 1>
Stone Age
The species who made the Pliocene tools remains unknown . Fragments of Australopithecus garhi , Australopithecus aethiopicus and Homo , possibly Homo habilis ,
have been found in sites near the age of the Gona tools . End of the Stone Age Innovation of the technique of smelting ore ended the Stone Age and began the
Bronze Age . The first most significant metal manufactured was bronze , an alloy of copper and tin , each of which was smelted separately . The transition from
the Stone Age to the Bronze Age was a period during which modern people could smelt copper , but did not yet manufacture bronze , a time known as the Copper Age
, or more technically the Chalcolithic , `` copper - stone '' age . The Chalcolithic by convention is the initial period of the Bronze Age . The Bronze Age was
followed by the Iron Age . The transition out of the Stone Age occurred between 6000 BCE and 2500 BCE for much of humanity living in North Africa and Eurasia .
</item 1>

<item 2>
Stone Age
The Americas notably did not develop a widespread behavior of smelting Bronze or Iron after the Stone Age period , although the technology existed . Stone tool
manufacture continued even after the Stone Age ended in a given area . In Europe and North America , millstones were in use until well into the 20th century ,
and still are in many parts of the world . Concept of the Stone Age The terms `` Stone Age '' , `` Bronze Age '' , and `` Iron Age '' were never meant to
suggest that advancement and time periods in prehistory are only measured by the type of tool material , rather than , for example , social organization , food
sources exploited , adaptation to climate , adoption of agriculture , cooking , settlement and religion . Like pottery , the typology of the stone tools
combined with the relative sequence of the types in various regions provide a chronological framework for the evolution of man and society . They serve as
diagnostics of date , rather than characterizing the people or the society . Lithic analysis is a major and specialised form of archaeological investigation .
It involves the measurement of the stone tools to determine their typology , function and the technology involved .
</item 2>

<item 3>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 3>

<item 4>
Stone Age
This was the first Holocene extinction event . It possibly forced modification in the dietary habits of the humans of that age and with the emergence of
agricultural practices , plant - based foods also became a regular part of the diet . A number of factors have been suggested for the extinction : certainly
over-hunting , but also deforestation and climate change . The net effect was to fragment the vast ranges required by the large animals and extinguish them
piecemeal in each fragment . Shelter and habitat Around 2 million years ago , Homo habilis is believed to have constructed the first man - made structure in
East Africa , consisting of simple arrangements of stones to hold branches of trees in position . A similar stone circular arrangement believed to be around
380,000 years old was discovered at Terra Amata , near Nice , France . ( Concerns about the dating have been raised , see Terra Amata ) . Several human habitats
dating back to the Stone Age have been discovered around the globe , including : A tent - like structure inside a cave near the Grotte du Lazaret , Nice ,
France .
</item 4>

<item 5>
Stone Age
Globally , societies were hunter - gatherers but evidence of regional identities begins to appear in the wide variety of stone tool types being developed to
suit very different environments . Epipaleolithic / Mesolithic Main articles : Epipaleolithic and Mesolithic The period starting from the end of the last ice
age , 10,000 years ago , to around 6,000 years ago was characterized by rising sea levels and a need to adapt to a changing environment and find new food
sources . The development of Mode 5 ( microlith ) tools began in response to these changes . They were derived from the previous Paleolithic tools , hence the
term Epipaleolithic , or were intermediate between the Paleolithic and the Neolithic , hence the term Mesolithic ( Middle Stone Age ) . The choice of a word
depends on exact circumstances and the inclination of the archaeologists excavating the site . Microliths were used in the manufacture of more efficient
composite tools , resulting in an intensification of hunting and fishing and with increasing social activity the development of more complex settlements , such
as Lepenski Vir . Domestication of the dog as a hunting companion probably dates to this period .
</item 5>

<item 6>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 6>

<item 7>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 7>

<item 8>
Stone Age
Due to the increased need to harvest and process plants , ground stone and polished stone artifacts became much more widespread , including tools for grinding ,
cutting , and chopping . Skara Brae located on Orkney island off Scotland is one of Europe 's best examples of a Neolithic village . The community contains
stone beds , shelves and even an indoor toilet linked to a stream . The first large - scale constructions were built , including settlement towers and walls ,
e.g. , Jericho and ceremonial sites , e.g. : Stonehenge . The Ġgantija temples of Gozo in the Maltese archipelago are the oldest surviving free standing
structures in the world , erected c. 3600 -- 2500 BCE . The earliest evidence for established trade exists in the Neolithic with newly settled people importing
exotic goods over distances of many hundreds of miles . These facts show that there were sufficient resources and co-operation to enable large groups to work on
these projects . To what extent this was a basis for the development of elites and social hierarchies is a matter of ongoing debate .
</item 8>

<item 9>
Stone Age
Its beginnings are roughly contemporaneous with the European Upper Paleolithic . It lasts until historical times and this includes cultures corresponding to
Mesolithic and Neolithic in other regions . Material culture Tools Stone tools were made from a variety of stones . For example , flint and chert were shaped (
or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell ,
antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make
pottery . Agriculture was developed and certain animals were domesticated as well . Some species of non-primates are able to use stone tools , such as the sea
otter , which breaks abalone shells with them . Primates can both use and manufacture stone tools . This combination of abilities is more marked in apes and men
, but only men , or more generally Hominans , depend on tool use for survival .
</item 9>

<item 10>
Stone Age
Stone Age - wikipedia Stone Age Jump to : navigation , search For other uses , see Stone Age ( disambiguation ) . Ġgantija temples in Gozo , Malta . Some of the
world 's oldest free - standing structures . The Stone Age ↑ before Homo ( Pliocene ) Paleolithic Lower Paleolithic Late Stone Age Homo Control of fire Stone
tools Middle Paleolithic Middle Stone Age Homo neanderthalensis Homo sapiens Recent African origin of modern humans Upper Paleolithic Late Stone Age Behavioral
modernity , Atlatl , Origin of the domestic dog Epipaleolithic Mesolithic Microliths , Bow , Canoe Natufian Khiamian Tahunian Heavy Neolithic Shepherd Neolithic
Trihedral Neolithic Pre-Pottery Neolithic Neolithic Neolithic Revolution , Domestication Pottery Neolithic Pottery ↓ Chalcolithic The Stone Age was a broad
prehistoric period during which stone was widely used to make implements with an edge , a point , or a percussion surface . The period lasted roughly 3.4
million years and ended between 8700 BCE and 2000 BCE with the advent of metalworking .
</item 10>
=== END ITEM id=93e89c88c19984d1 ===

=== ITEM id=2ccdf22665503f8c ===
Gold sentences and facts:
Sentence 0: In the aftermath of the disputed 1824 presidential election , the separate factions took on many characteristics of parties in their own right . Adams ' supporters , in league with Clay , favored modernization , banks , industrial development and federal spending for roads and other internal improvements , which the Old Republicans and the Jackson men usually opposed . Writing in his personal journal on December 13 , 1826 , President Adams noted the difficulty he faced in attempting to be nonpartisan in appointing men to office :
  Fact 0.0: After the disputed 1824 presidential election, the separate factions took on many characteristics of parties in their own right.
  Fact 0.1: Adams' supporters, in league with Clay, favored modernization.
  Fact 0.2: Adams' supporters, in league with Clay, favored banks.
  Fact 0.3: Adams' supporters, in league with Clay, favored industrial development.
  Fact 0.4: Adams' supporters, in league with Clay, favored federal spending for roads and other internal improvements.
  Fact 0.5: The Old Republicans and the Jackson men usually opposed these positions.
  Fact 0.6: President Adams wrote in his personal journal on December 13, 1826.
  Fact 0.7: President Adams noted in his personal journal on December 13, 1826 the difficulty he faced in attempting to be nonpartisan in appointing men to office.

Retrieved items:
<item 1>
Democratic-Republican Party
Democratic - Republican party - wikipedia Democratic - Republican party Jump to : navigation , search Not to be confused with the Democratic or the Republican
Party of the United States . `` Democratic Republican '' redirects here . For other uses , see Democratic Republican ( disambiguation ) . Democratic -
Republican Party Other name Jefferson Republicans Leader Thomas Jefferson James Madison James Monroe John Quincy Adams Founded 1792 ( 1792 ) Dissolved 1825 (
1825 ) Preceded by Anti-Administration party Succeeded by Democratic Party ( Jacksonians ) National Republican Party ( Anti-Jacksonians ) Ideology Agrarianism
Anti-Federalism Jeffersonianism Republicanism Colors Red White Blue Politics of United States Political parties Elections The Democratic - Republican Party was
an American political party formed by Thomas Jefferson and James Madison between 1791 and 1793 to oppose the centralizing policies of the new Federalist Party
run by Alexander Hamilton , who was secretary of the treasury and chief architect of George Washington 's administration . From 1801 to 1825 , the new party
controlled the presidency and Congress as well as most states during the First Party System .
</item 1>

<item 2>
Democratic-Republican Party
It began in 1791 as one faction in Congress and included many politicians who had been opposed to the new constitution . They called themselves `` Republicans
'' after their ideology , republicanism . They distrusted the Federalist commitment to republicanism . The party splintered in 1824 into the Jacksonian movement
( which became the Democratic Party in 1828 ) and the short - lived National Republican Party ( later succeeded by the Whig Party ) . The term `` Democratic -
Republican '' is used especially by modern political scientists for the first `` Republican Party '' ( as opposed to the modern Republican Party founded in 1854
) . It is also known as the Jeffersonian Republicans . Historians typically use the title `` Republican Party '' . An `` Anti-Administration '' faction met
secretly in the national capital ( Philadelphia ) to oppose Hamilton 's financial programs . Jefferson denounced the programs as leading to monarchy and
subversive of republicanism . Jefferson needed to have a nationwide party to challenge the Federalists , which Hamilton was building up with allies in major
cities .
</item 2>

<item 3>
Democratic-Republican Party
eds . Beyond the Founders : New Approaches to the Political History of the Early American Republic ( 2004 ) Ray , Kristofer . `` The Republicans Are the Nation
? Thomas Jefferson , William Duane , and the Evolution of the Republican Coalition , 1809 -- 1815 . '' American Nineteenth Century History 14.3 ( 2013 ) : 283
-- 304 . Risjord , Norman K. ; The Old Republicans : Southern Conservatism in the Age of Jefferson ( 1965 ) on the Randolph faction . Sharp , James Roger .
American Politics in the Early Republic : The New Nation in Crisis ( 1993 ) detailed narrative of 1790s Smelser , Marshall . The Democratic Republic 1801 --
1815 ( 1968 ) , survey of political history Van Buren , Martin . Van Buren , Abraham , Van Buren , John , ed . Inquiry Into the Origin and Course of Political
Parties in the United States ( 1867 ) ( ISBN 1 - 4181 - 2924 - 0 ) Wiltse , Charles Maurice .
</item 3>

<item 4>
Democratic-Republican Party
Politicians ever since have used the issue of a high national debt to denounce the other party for profligacy and a threat to fiscal soundness and the nation 's
future . Monroe and Adams ( 1816 -- 1828 ) ( edit ) In rapidly expanding western states , the Federalists had few supporters . Every state had a distinct
political geography that shaped party membership . In Pennsylvania , the Republicans were weakest around Philadelphia and strongest in Scots - Irish settlements
in the west . Members came from all social classes , but came predominantly from the poor , subsistence farmers , mechanics and tradesmen . After the War of
1812 , partisanship subsided across the young republic -- people called it the Era of Good Feelings . James Monroe narrowly won the party 's nomination for
President in Congress over William Crawford in 1816 and defeated Federalist Rufus King in the general election . In the early years of the party , the key
central organization grew out of caucuses of Congressional leaders in Washington . However , the key battles to choose electors occurred in the states , not in
the caucus .
</item 4>

<item 5>
Democratic-Republican Party
Thomas Jefferson wrote on the state of party politics in the early 1820s : An opinion prevails that there is no longer any distinction , that the republicans &
Federalists are completely amalgamated but it is not so . The amalgamation is of name only , not of principle . All indeed call themselves by the name of
Republicans , because that of Federalists was extinguished in the battle of New Orleans . But the truth is that finding that monarchy is a desperate wish in
this country , they rally to the point which they think next best , a consolidated government . Their aim is now therefore to break down the rights reserved by
the constitution to the states as a bulwark against that consolidation , the fear of which produced the whole of the opposition to the constitution at its birth
. Hence new Republicans in Congress , preaching the doctrines of the old Federalists , and the new nick - names of Ultras and Radicals . But I trust they will
fail under the new , as the old name , and that the friends of the real constitution and union will prevail against consolidation , as they have done against
monarchism .
</item 5>

<item 6>
Democratic-Republican Party
Jefferson and Madison often used the terms `` republican '' and `` Republican party '' in their letters . The 1804 Convention of Republican members of Congress
that renominated Jefferson described itself as a `` regular republican caucus '' . The name Democratic - Republican was used by contemporaries only occasionally
. The term `` republican '' was in widespread usage from the 1770s to describe the type of government the break - away colonies wanted to form : a republic of
three separate branches of government derived from some principles and structure from ancient republics ; especially the emphasis on civic duty and the
opposition to corruption , elitism , aristocracy and monarchy . The word is used in the United States Constitution . Legacy ( edit ) Further information : First
Party System and Second Party System A split appeared in the then Republican party during the 1824 elections ( at the end of the Monroe administration ) . When
the election was thrown to the House of Representatives , Henry Clay backed John Quincy Adams to deny the presidency to Andrew Jackson , a longtime political
rival . Jackson defeated Adams in 1828 and in the next election the first Democratic national convention took place in Baltimore , Maryland on May 21 -- 23 ,
1832 .
</item 6>

<item 7>
Democratic-Republican Party
Tompkins 1818 / 1819 30 / 42 5 1820 / 1821 39 / 46 9 1822 / 1823 33 / 48 6 See also ( edit ) Anti-Federalism History of the United States Democratic Party
Jacksonian democracy Jeffersonian democracy List of political parties in the United States References ( edit ) Jump up ^ Ohio History Connection . `` Democratic
- Republican Party '' . Ohio History Central . Retrieved August 30 , 2017 . Democratic - Republicans favored keeping the U.S. economy based on agriculture and
said that the U.S. should serve as the agricultural provider for the rest of the world ( ... ) . Economically , the Democratic - Republicans wanted to remain a
predominantly agricultural nation , ( ... ) . Jump up ^ `` Anti-Federalist vs. Federalist '' . Diffen . Jump up ^ Rich Rubino ( June 13 , 2013 ) . `` Democratic
and Republican Ideologies Undergo Dramatic Role Reversal '' . HuffPost . Retrieved August 30 , 2017 .
</item 7>

<item 8>
Democratic-Republican Party
I scarcely know myself which is most to be deprecated , a consolidation , or dissolution of the states . The horrors of both are beyond the reach of human
foresight . In the aftermath of the disputed 1824 presidential election , the separate factions took on many characteristics of parties in their own right .
Adams ' supporters , in league with Clay , favored modernization , banks , industrial development and federal spending for roads and other internal improvements
, which the Old Republicans and the Jackson men usually opposed . Writing in his personal journal on December 13 , 1826 , President Adams noted the difficulty
he faced in attempting to be nonpartisan in appointing men to office : And it is upon the occasion of appointments to office that all the wormwood and the gall
of the old party hatred ooze out . Not a vacancy to any office occurs but there is a distinguished federalist started and pushed home as a candidate to fill it
-- always well qualified , sometimes in an eminent degree , and yet so obnoxious to the Republican party that he can not be appointed without exciting a
vehement clamor against him and against the Administration .
</item 8>

<item 9>
Democratic-Republican Party
HuffPost . Retrieved August 30 , 2017 . Jump up ^ `` Democratic - Republican Party '' . Encyclopædia Britannica . July 20 , 1998 . Retrieved August 30 , 2017 .
The Republicans contended that the Federalists harboured aristocratic attitudes and that their policies placed too much power in the central government and
tended to benefit the affluent at the expense of the common man . Jump up ^ `` Democratic - Republican Party '' . The Gilder Lehrman Institute of American
History . Retrieved December 7 , 2014 . Jump up ^ Susan Dunn ( 2004 ) . Jefferson 's Second Revolution : The Election of 1800 and the Triumph of Republicanism .
Houghton Mifflin Harcourt . p. 279 . ISBN 0618131647 . Jump up ^ Paul Kleppner , et . al .
</item 9>

<item 10>
Democratic-Republican Party
Jump up ^ Paul Kleppner , et . al . The Evolution of American Electoral Systems ( 1981 ) , ch 3 Jump up ^ James Madison to Thomas Jefferson , March 2 , 1794 ``
I see by a paper of last evening that even in New York a meeting of the people has taken place , at the instance of the Republican Party , and that a committee
is appointed for the like purpose . '' Thomas Jefferson to President Washington , May 23 , 1792 `` The republican party , who wish to preserve the government in
its present form , are fewer in number . They are fewer even when joined by the two , three , or half dozen anti-federalists ... '' Jump up ^ William Nesbit
Chambers , Political Parties in a New Nation : The American Experience , 1776 -- 1809 ( 1963 ) pp 81 -- 91 . Jump up ^ Saul Cornell , The Other Founders :
Anti-Federalism and the Dissenting Tradition in America , 1788 -- 1828 ( 1999 ) Jump up ^ Elkins and McKitrick , The Age of Federalism p. 288 .
</item 10>
=== END ITEM id=2ccdf22665503f8c ===

=== ITEM id=cbc5c538d774c827 ===
Gold sentences and facts:
Sentence 0: Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and Randall Counties, Texas, United States.
  Fact 0.0: Rick Husband Amarillo International Airport has the IATA code AMA.
  Fact 0.1: Rick Husband Amarillo International Airport has the ICAO code KAMA.
  Fact 0.2: Rick Husband Amarillo International Airport has the FAA LID AMA.
  Fact 0.3: Rick Husband Amarillo International Airport is a public airport.
  Fact 0.4: Rick Husband Amarillo International Airport is six miles (10 km) east of downtown Amarillo.
  Fact 0.5: Rick Husband Amarillo International Airport is in Potter and Randall Counties, Texas, United States.
Sentence 1: Grand Forks International Airport (IATA: GFK, ICAO: KGFK, FAA LID: GFK) is a public airport five miles (8 km) northwest of Grand Forks, in Grand Forks County, North Dakota.
  Fact 1.0: Grand Forks International Airport has the IATA code GFK.
  Fact 1.1: Grand Forks International Airport has the ICAO code KGFK.
  Fact 1.2: Grand Forks International Airport has the FAA LID GFK.
  Fact 1.3: Grand Forks International Airport is a public airport.
  Fact 1.4: Grand Forks International Airport is five miles (8 km) northwest of Grand Forks.
  Fact 1.5: Grand Forks International Airport is in Grand Forks County, North Dakota.

Retrieved items:
<item 1>
Lea County Regional Airport
Lea County Regional Airport (IATA: HOB, ICAO: KHOB) (Lea County-Hobbs Airport) is four miles (6.4 km) west of Hobbs, in Lea County, New Mexico.

 The airport covers 898 acre and has three runways.

 It is an FAA certified commercial airport served by United Airlines' affiliate with daily regional flights.

 Lea County Regional Airport is the largest of the three airports owned and operated by Lea County Government.

 Lea County also owns and operated two general aviation airports in Lovington and Jal, New Mexico.
</item 1>

<item 2>
Grand Forks International Airport
Grand Forks International Airport (IATA: GFK, ICAO: KGFK, FAA LID: GFK) is a public airport five miles (8 km) northwest of Grand Forks, in Grand Forks County,
North Dakota.

 GFK has no scheduled passenger flights out of the country but has an "international" title (like many other airports) because it has customs service for
arrivals from Canada and other countries.
</item 2>

<item 3>
Texarkana Regional Airport
Texarkana Regional Airport (IATA: TXK, ICAO: KTXK, FAA LID: TXK) , also known as Webb Field, is a public use airport located three nautical miles (6 km)
northeast of the central business district of Texarkana, a city in Miller County, Arkansas, United States.

 It is owned by the Texarkana Airport Authority.

 The airport is located within the city limits of Texarkana, roughly 3 miles east of State Line Avenue.

 The front gate opens to the northwest, at the intersection of Arkansas Boulevard and U.S. Route 67.

 A Union Pacific Railroad line runs parallel to US 67 on the side of the highway facing the airport.

 It is mostly used for general aviation, but is also served by American Eagle.
</item 3>

<item 4>
Downtown Grand Forks
Downtown Grand Forks is the original commercial center of Grand Forks, North Dakota.

 Located on the western bank of the Red River of the North, the downtown neighborhood is situated near the fork of the Red River and the Red Lake River.

 While downtown is no longer the dominant commercial area of the Greater Grand Forks community, it remains the historic center of Grand Forks.

 An 80.4 acre portion was listed on the National Register of Historic Places in 2005, as Downtown Grand Forks Historic District.

 Today, downtown Grand Forks is home to many offices, stores, restaurants, and bars.
</item 4>

<item 5>
Salt Lake City International Airport
Salt Lake City International Airport (IATA: SLC, ICAO: KSLC, FAA LID: SLC) is a civil-military airport located about 4 miles west of Downtown Salt Lake City,
Utah in the United States.

 The airport is the closest commercial airport for more than 2.5 million people and is within a 30-minute drive of nearly 1.3 million jobs.
</item 5>

<item 6>
Yakutat Airport
Yakutat Airport (IATA: YAK, ICAO: PAYA, FAA LID: YAK) is a state owned, public use airport located three nautical miles (6 km) southeast of the central business
district of Yakutat, a city and borough in the U.S. state of Alaska which has no road access to the outside world.

 Airline service is subsidized by the Essential Air Service program.
</item 6>

<item 7>
Red Lake River
The Red Lake River (French: "Rivière du Lac Rouge"; Ojibwe: "Miskwaagamiiwi-zaaga'iganiiwi-ziibi") is a river located in northwestern Minnesota.

 The river begins on the western side of the Lower Red Lake and flows westward.

 After passing through Thief River Falls, Red Lake Falls, and Crookston, the river merges with the Red River of the North in East Grand Forks.

 The total length of the river is 193 miles (310.6 km).

 The term "Forks" in Grand Forks comes from this forking (confluence) of the Red and Red Lake rivers near downtown Grand Forks.
</item 7>

<item 8>
San Antonio International Airport
San Antonio International Airport (IATA: SAT, ICAO: KSAT, FAA LID: SAT) is an international airport located in San Antonio, Texas and serving the Greater San
Antonio metropolitan area.

 It is located in Uptown Central San Antonio, about 8 miles north of Downtown.

 Its has three runways and covers 2,305 acres (933 ha).

 Its elevation is 809 ft above sea level.

 SAT is a Class C airport.
</item 8>

<item 9>
Rick Husband Amarillo International Airport
Rick Husband Amarillo International Airport (IATA: AMA, ICAO: KAMA, FAA LID: AMA) is a public airport six miles (10 km) east of downtown Amarillo, in Potter and
Randall Counties, Texas, United States.

 The airport was renamed in 2003 after NASA astronaut and Amarillo native Rick Husband, who died in the Space Shuttle "Columbia" disaster in February of that
year.
</item 9>

<item 10>
Emerado, North Dakota
Emerado is a city in Grand Forks County, North Dakota, United States located near Grand Forks Air Force Base.

 It is part of the "Grand Forks, ND-MN Metropolitan Statistical Area" or "Greater Grand Forks".

 The population was 414 at the 2010 census.

 Grand Forks Air Force Base is located near Emerado.
</item 10>

<item 11>
Raleigh Executive Jetport
Raleigh Exec: The Raleigh Executive Jetport @ Sanford-Lee County or Raleigh Exec Jetport at Sanford-Lee CountyFAA Airport Master Record for TTA (Form 5010 )
(ICAO: KTTA, FAA LID: TTA) is a public use airport located seven nautical miles (8 mi, 13 km) northeast of the central business district of Sanford, a city in
Lee County, North Carolina, United States.

 It is owned by the Sanford-Lee County Regional Airport Authority and was previously known as Sanford-Lee County Regional Airport.

 This airport is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "reliever airport" for Raleigh-Durham
International Airport.
</item 11>

<item 12>
John D. Odegard School of Aerospace Sciences
The John D. Odegard School of Aerospace Sciences (UND Aerospace) is a multidisciplinary college within the University of North Dakota (UND) in Grand Forks,
North Dakota.

 The school was formed in 1968.

 The majority of the school's fleet of over 120 aircraft is based at nearby Grand Forks International Airport and is the largest fleet of civilian flight
training aircraft in North America.

 UND Aerospace also operates flight training centers in Crookston, Minnesota, and Phoenix, Arizona.

 Today, the school has many aerospace-related programs including commercial aviation (fixed wing and rotorcraft), air traffic control, airport management, Space
Studies, Computer Science, Atmospheric Sciences, and Earth System Science & Policy.

 Currently, the school has over 500 faculty and 1,900 students making it the second largest of UND’s degree-granting colleges.

 The present dean of the school is Dr. Paul Lindseth.
</item 12>

<item 13>
Grand Forks Municipal Airport
Grand Forks Municipal Airport is a former airport, located within current city limits approximately 3 mi west-northwest of central Grand Forks, North Dakota.

 It was closed shortly after World War II and is now redeveloped as part of the urban area of Grand Forks.
</item 13>

<item 14>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 14>

<item 15>
Hoonah Airport
Hoonah Airport (IATA: HNH, ICAO: PAOH, FAA LID: HNH) is a state-owned public-use airport located one nautical mile (2 km) southeast of the central business
district of Hoonah, Alaska.
</item 15>

<item 16>
Grand Sky
Grand Sky is an UAS (unmanned aerial systems)-specific business and aviation park located at Grand Forks Air Force Base near Grand Forks, North Dakota.

 A groundbreaking for the development was held in September 2015, making it the first UAS business and aviation park in the U.S.

 The park consists of 217 acres and includes access to the Grand Forks Air Force Base runway for large UAS flights.
</item 16>

<item 17>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 17>

<item 18>
RAAF Base Amberley
RAAF Base Amberley (ICAO: YAMB) is a Royal Australian Air Force (RAAF) military airbase located 8 km southwest of Ipswich, Queensland in Australia and 50 km
southwest of Brisbane.

 It is currently home to No. 1 Squadron and No. 6 Squadron (operating the F/A-18F Super Hornet), No. 33 Squadron (taking delivery of the Airbus KC-30A) and No.
36 Squadron (operating the Boeing C-17 Globemaster III jet transport).

 Amberley is also home to Army units making up the 9th Force Support Battalion (9FSB).

 Located on 1600 ha , RAAF Amberley is the largest operational base in the RAAF, employing over 5,000 uniformed and civilian personnel.

 There are a variety of other formations on the base such as training colleges and maintenance areas.

 Amberley's largest squadron in terms of personnel is No. 382 Expeditionary Combat Support Squadron RAAF (ECSS) providing both garrison and deployed combat
support.
</item 18>

<item 19>
Grand Forks International
The Grand Forks International (GFI) is an annual international invitational baseball tournament hosted at James Donaldson Park in Grand Forks, British Columbia.

 The GFI is the largest invitational baseball tournament in Canada and is a large part of the culture in Grand Forks.

 The tournament is also notable for being run entirely by volunteers.
</item 19>

<item 20>
Texas Air &amp; Space Museum
The Texas Air & Space Museum is an aviation museum located near Rick Husband Amarillo International Airport in Amarillo, Texas.

 The museum displays civilian and military aircraft as well as a wide range of air and space artifacts.
</item 20>
=== END ITEM id=cbc5c538d774c827 ===

=== ITEM id=f3dafcbfcfc67855 ===
Gold sentences and facts:
Sentence 0: The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in certain tasks in the kitchen .
  Fact 0.0: The concept was developed by Georges Auguste Escoffier.
  Fact 0.1: The structured team system delegates responsibilities to different individuals.
  Fact 0.2: The individuals who receive delegated responsibilities specialize in certain tasks in the kitchen.

Retrieved items:
<item 1>
Brigade de cuisine
Chef de cuisine ( kitchen chef ; literally `` chief of kitchen '' ) is responsible for overall management of kitchen ; supervises staff , creates menus and new
recipes with the assistance of the restaurant manager , makes purchases of raw food items , trains apprentices , and maintains a sanitary and hygienic
environment for the preparation of food . Sous - chef de cuisine ( deputy / second kitchen chef ; literally `` subchief '' ) receives orders directly from the
chef de cuisine for the management of the kitchen , and often serves as the representative when the chef de cuisine is not present . Saucier ( saucemaker /
sauté cook ) prepares sauces and warm hors d'oeuvres , completes meat dishes , and in smaller restaurants , may work on fish dishes and prepare sautéed items .
This is one of the most respected positions in the kitchen brigade . Chef de partie ( senior chef ; literally `` chief of party '' ; party used here as a group
, in the sense of a military detail ) is responsible for managing a given station in the kitchen , specializing in preparing particular dishes there . Those who
work in a lesser station are commonly referred to as a demi - chef .
</item 1>

<item 2>
Bed
So much gold was used that the velvet scarcely showed . Napoleon I 's bed In the 18th century feather pillows were first used as coverings in Germany , which in
the fashions of the bed and the curious etiquette connected with the bedchamber followed France for the most part . The beds were a la duchesse , but in France
itself there was great variety both of name and shape . The custom of the `` bed of justice '' upon which the king of France reclined when he was present in
parliament , the princes being seated , the great officials standing , and the lesser officials kneeling , was held to denote the royal power even more than the
throne . Louis XI is credited with its first use and the custom lasted till the end of the monarchy . In the chambre de parade , where the ceremonial bed was
placed , certain persons , such as ambassadors or great lords , whom it was desired to honour , were received in a more intimate fashion than the crowd of
courtiers . At Versailles women received their friends in their beds , both before and after childbirth , during periods of mourning , and even directly after
marriage -- in fact in any circumstances which were thought deserving of congratulation or condolence .
</item 2>

<item 3>
Brigade de cuisine
6 June 2014 . Retrieved 3 May 2017 . Jump up ^ `` The Kitchen Brigade - Lucky Peach '' . 28 October 2015 . Retrieved 3 May 2017 . ^ Jump up to : Dominé , 32 . ^
Jump up to : Dominé , 33 . ^ Jump up to : The Culinary Institute of America , 8 . References ( edit ) Dominé , André ( ed . ) . Culinaria France . Cologne :
Könemann Verlagsgesellschaft mbh , 1998 . ISBN 978 - 3 - 8331 - 1129 - 7 The Culinary Institute of America ( 2006 ) . The Professional Chef ( 8th ed . ) .
Hoboken , New Jersey : John Wiley & Sons . ISBN 978 - 0 - 7645 - 5734 - 7 . Patrick Rambourg , Histoire de la cuisine et de la gastronomie françaises , Paris ,
Ed . Perrin ( coll . tempus n ° 359 ) , 2010 , 381 pages .
</item 3>

<item 4>
Dance
Members of the court nobility took part as performers . During the reign of Louis XIV , himself a dancer , dance became more codified . Professional dancers
began to take the place of court amateurs , and ballet masters were licensed by the French government . The first ballet dance academy was the Académie Royale
de Danse ( Royal Dance Academy ) , opened in Paris in 1661 . Shortly thereafter , the first institutionalized ballet troupe , associated with the Academy , was
formed ; this troupe began as an all - male ensemble but by 1681 opened to include women as well . 20th century concert dance brought an explosion of innovation
in dance style characterized by an exploration of freer technique . Early pioneers of what became known as modern dance include Loie Fuller , Isadora Duncan ,
Mary Wigman and Ruth St. Denis . The relationship of music to dance serves as the basis for Eurhythmics , devised by Emile Jaques - Dalcroze , which was
influential to the development of Modern dance and modern ballet through artists such as Marie Rambert .
</item 4>

<item 5>
Brigade de cuisine
Confiseur in larger restaurants , prepares candies and petits fours instead of the pâtissier . Glacier in larger restaurants , prepares frozen and cold desserts
instead of the pâtissier . Décorateur in larger restaurants , prepares show pieces and specialty cakes instead of the pâtissier . Boulanger ( baker ) in larger
restaurants , prepares bread , cakes , and breakfast pastries instead of the pâtissier . Boucher ( butcher ) butchers meats , poultry , and sometimes fish ; may
also be in charge of breading meat and fish items . Aboyeur ( announcer / expediter ) takes orders from the dining room and distributes them to the various
stations ; may also be performed by the sous - chef de partie . Communard prepares the meal served to the restaurant staff . Garçon de cuisine ( literally ``
kitchen boy '' ) in larger restaurants , performs preparatory and auxiliary work for support . See also ( edit ) Food portal Auguste Escoffier Chef List of
restaurant terminology Maître d'hôtel , a front of house head Notes ( edit ) Jump up ^ `` Escoffier Kitchen Brigade System Then and Now '' .
</item 5>

<item 6>
List of Marvel Comics characters: B
Roekel 's men acquired the bodies . The corpses were perfect specimens : intact and filled with the lethal bio-weapon gas mixture , their flesh was still alive
. Elements of the hundred man platoon were combined with a single consciousness - the consciousness of the former platoon 's commanding officer , Rick Landau .
Brigade is capable of firing a variety of plasma bolts / ammunition from his hands and shoulders . Using this power , combined with his high rate - of - fire he
can decimate even the strongest opponents quickly and with ease . But , being a work in progress , certain mental ' irregularities ' had not been perfected .
Brigade was prone to fits of dissociative identity seizures where any number of his former teammates ' personalities broke out , rejecting the singular identity
. Besides this , Brigade is the ultimate warrior . During the imperfect invasion of New York City , Brigade encountered and fought against Wolverine . He
defeated Wolverine and later on was toppled by Iron Man during a raid on Van Roekel headquarters where all the other mutant specimens were being held in
captivity .
</item 6>

<item 7>
Critics interpret “The Chinese Restaurant” as exploring confinement in a small space, a recurring Seinfeld theme, and food’s role in character identity and
social contracts. Elaine’s complaint about seating prompts analysis of restaurant queues as rationing mechanisms designed for economic efficiency. The episode
was widely praised: The Charlotte Observer called it the series’ best, The Star-Ledger included it among 50 events that shaped television, and reviewers lauded
Julia Louis-Dreyfus and Jason Alexander; The A.V
</item 7>

<item 8>
Brigade de cuisine
Those who work in a lesser station are commonly referred to as a demi - chef . Cuisinier ( cook ) is an independent position , usually preparing specific dishes
in a station ; may also be referred to as a cuisinier de partie . Commis ( junior cook ) also works in a specific station , but reports directly to the chef de
partie and takes care of the tools for the station . Apprenti ( e ) ( apprentice ) are often students gaining theoretical and practical training in school and
work experience in the kitchen . They perform preparatory work and / or cleaning work . Plongeur ( dishwasher or kitchen porter ) cleans dishes and utensils ,
and may be entrusted with basic preparatory jobs . Marmiton ( pot and pan washer , also known as kitchen porter ) in larger restaurants , takes care of all the
pots and pans instead of the plongeur . Rôtisseur ( roast cook ) manages a team of cooks that roasts , broils , and deep fries dishes . Grillardin ( grill cook
) in larger kitchens , prepares grilled foods instead of the rôtisseur .
</item 8>

<item 9>
Low-paid U.S. jobs were concentrated in food service, alongside farming, personal care, and grounds maintenance. Reported wages varied by year: waiters’ median
was $3.14/hour in one dataset, while several food-service roles clustered near $7.24–$7.78; 2008 sector medians were $8.59–$10.52. Federal rules permit
subminimum rates for some new, student, and under-18 workers. The brigade de cuisine,
</item 9>

<item 10>
Battles of Saratoga
French aid Once news of Burgoyne 's surrender reached France , King Louis XVI decided to enter into negotiations with the Americans that resulted in a formal
Franco - American alliance and French entry into the war . This moved the conflict onto a global stage . As a consequence , Britain was forced to divert
resources used to fight the war in North America to theaters in the West Indies and Europe , and rely on what turned out to be the chimera of Loyalist support
in its North American operations . Being defeated by the British in the French and Indian War more than a decade earlier , France found an opportunity of
revenge by aiding the colonists throughout the Revolutionary War . Prior to the Battle of Saratoga , France did n't fully aid the colonists . However , after
the Battles of Saratoga were conclusively won by the colonists , France realized that the Americans had the hope of winning the war , and began fully aiding the
colonists by sending soldiers , donations , loans , military arms , and supplies .
</item 10>

<item 11>
Brigade de cuisine
tempus n ° 359 ) , 2010 , 381 pages . ISBN 978 - 2 - 262 - 03318 - 7 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Brigade_de_cuisine&oldid=783032044 '' Categories : Food services occupations Restaurant terminology Culinary
terminology Hidden categories : Use dmy dates from April 2011 Talk Contents About Wikipedia Deutsch Español Français Italiano Magyar 日本 語 Shqip Edit links This
page was last edited on 30 May 2017 , at 18 : 15 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 11>

<item 12>
The excerpt is a bibliography on federalism, citing BBC News (1 June 1998), scholarship on French federalism and revolt during the French Revolution, a study of
the durability of EU federalism, Bernt Engelmann’s work on German history, and the U.S. Constitution with explanatory notes.
</item 12>

<item 13>
The brigade de cuisine is a kitchen hierarchy developed by Georges Auguste Escoffier for restaurants and hotels with large staffs. It divides work among
specialists, though smaller kitchens combine roles. The chef de cuisine manages staff, menus, purchasing, training, and hygiene; the sous-chef assists. Station
chefs and cooks handle tasks such as sauces, roasting, fish, vegetables, pantry, and pastry. Other roles include apprentices, dishwashers, butchers, bakers, and
an exped
</item 13>

<item 14>
Brigade de cuisine
Brigade de cuisine - wikipedia Brigade de cuisine Jump to : navigation , search Brigade de cuisine ( French : ( bʁiɡad də kɥizin ) , kitchen brigade ) is a
system of hierarchy found in restaurants and hotels employing extensive staff , commonly referred to as `` kitchen staff '' in English - speaking countries .
The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in
certain tasks in the kitchen . Contents ( hide ) 1 List of positions 2 See also 3 Notes 4 References List of positions ( edit ) This is an exhaustive list of
the different members of the kitchen brigade system . Only the largest of establishments would have an extensive staff of this size . As noted under some titles
, certain positions are combined into other positions when such a large staff is unnecessary . Note : Despite the use of chef in English as the title for a cook
, the word actually means `` chief '' or `` head '' in French . Similarly , cuisine means `` kitchen '' , but also refers to food or cooking generally , or a
type of food or cooking .
</item 14>

<item 15>
Drawing
The centuries have produced a canon of notable artists and draftsmen , each with their own distinct language of drawing , including : 14th , 15th and 16th :
Leonardo da Vinci Albrecht Dürer Hans Holbein the Younger Michelangelo Pisanello Raphael 17th : Claude Jacques de Gheyn II Guercino Nicolas Poussin Rembrandt
Peter Paul Rubens Pieter Saenredam 18th : François Boucher Jean - Honoré Fragonard Giovanni Battista Tiepolo Antoine Watteau 19th : Aubrey Beardsley Paul
Cézanne Jacques - Louis David Honoré Daumier Edgar Degas Théodore Géricault Francisco Goya Jean - Auguste - Dominique Ingres Pierre - Paul Prud'hon Odilon Redon
John Ruskin Georges Seurat Henri de Toulouse - Lautrec Vincent van Gogh 20th : Max Beckmann Jean Dubuffet M.C.
</item 15>

<item 16>
In 1954, entrepreneur Gerry Thomas introduced the TV dinner. A claim that the Boy Scouts of America desegregated by race that year lacks supporting evidence;
the text says none was found before 1974. The Cold War and Second Red Scare continued. Notable births listed include Bob Menendez, Richard Finch, Bill Evers,
Matt Groening, Margaux Hemingway, and Peter MacNicol.
</item 16>

<item 17>
Under Louis XIV, dance became formalized: professional dancers replaced court amateurs, ballet masters were licensed, and the Académie Royale de Danse opened in
Paris in 1661. Its troupe began as all-male and admitted women in 1681. In the 20th century, modern dance explored freer techniques, pioneered by Loie Fuller,
Isadora Duncan, Mary Wigman, and Ruth St. Denis. Émile Jaques-Dalcroze’s Eurhythmics linked
</item 17>

<item 18>
Brigade de cuisine
Friturier ( fry cook ) in larger kitchens , prepares fried foods instead of the rôtisseur . Poissonnier ( fish cook ) prepares fish and seafood dishes .
Entremetier ( entrée preparer ) prepares soups and other dishes not involving meat or fish , including vegetable dishes and egg dishes . Potager ( soup cook )
in larger kitchens , reports to the entremetier and prepares the soups . Legumier ( vegetable cook ) in larger kitchens , also reports to the entremetier and
prepares the vegetable dishes . Garde manger ( pantry supervisor ; literally `` food keeper '' ) is responsible for preparation of cold hors d'oeuvres , pâtés ,
terrines and aspics ; prepares salads ; organizes large buffet displays ; and prepares charcuterie items . Tournant ( spare hand / roundsman ) moves throughout
the kitchen , assisting other positions in kitchen . Pâtissier ( pastry cook ) prepares desserts and other meal - end sweets , and for locations without a
boulanger , also prepares breads and other baked items ; may also prepare pasta for the restaurant .
</item 18>

<item 19>
Thanksgiving dinner
New York : Lantern Books . p. 53 . ISBN 978 - 1 - 930051 - 88 - 1 . Jump up ^ Smith , Kathy M. ( 2001 ) . Gold Medal CCC Company 1538 : A Documentary . Paducah
, KY : Turner Pub. Co. p. 98 . ISBN 978 - 1 - 56311 - 642 - 1 . Jump up ^ `` The Project Gutenberg eBook of The White House Cookbook , by Mrs. F.L. Gillette &
Hugo Ziemann '' . Gutenberg.org. 2004 - 11 - 02 . Retrieved 2014 - 02 - 13 . Jump up ^ FOOD : Decontrolled . Time ( June 23 , 1947 ) . Retrieved March 27 , 2018
. Jump up ^ Humes , Michele ( November 23 , 2009 ) . `` The Way We Ate : The Year Harry Truman Passed on Pumpkin Pie '' . Diner 's Journal . The New York Times
. Retrieved November 17 , 2017 .
</item 19>

<item 20>
History of capitalism
The authors noted most for establishing the English mercantilist system include Gerard de Malynes and Thomas Mun , who first articulated the Elizabethan System
. The latter 's England 's Treasure by Forraign Trade , or the Balance of our Forraign Trade is The Rule of Our Treasure gave a systematic and coherent
explanation of the concept of balance of trade . It was written in the 1620s and published in 1664 . Mercantile doctrines were further developed by Josiah Child
. Numerous French authors helped to cement French policy around mercantilism in the 17th century . French mercantilism was best articulated by Jean - Baptiste
Colbert ( in office , 1665 -- 1683 ) , although his policies were greatly liberalised under Napoleon . Doctrines ( edit ) Under mercantilism , European
merchants , backed by state controls , subsidies , and monopolies , made most of their profits from the buying and selling of goods .
</item 20>
=== END ITEM id=f3dafcbfcfc67855 ===
