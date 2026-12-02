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

This file has 5 items.

=== ITEM id=3353d0d3328030c7 ===
Gold sentences and facts:
Sentence 0: Brunswick Golden Isles Airport (IATA: BQK, ICAO: KBQK, FAA LID: BQK) , previously known as Glynco Jetport, is a county-owned public-use airport located five nautical miles (9 km) north of the central business district of Brunswick, a city in Glynn County, Georgia, United States.
  Fact 0.0: Brunswick Golden Isles Airport has IATA code BQK.
  Fact 0.1: Brunswick Golden Isles Airport has ICAO code KBQK.
  Fact 0.2: Brunswick Golden Isles Airport has FAA LID BQK.
  Fact 0.3: Brunswick Golden Isles Airport was previously known as Glynco Jetport.
  Fact 0.4: Brunswick Golden Isles Airport is a county-owned public-use airport.
  Fact 0.5: Brunswick Golden Isles Airport is located five nautical miles (9 km) north of the central business district of Brunswick.
  Fact 0.6: Brunswick is a city in Glynn County, Georgia, United States.
Sentence 1: Lafayette Regional Airport (IATA: LFT, ICAO: KLFT, FAA LID: LFT) is a public airport two miles (4 km) southeast of Lafayette, in Lafayette Parish, Louisiana, United States.
  Fact 1.0: Lafayette Regional Airport has IATA code LFT.
  Fact 1.1: Lafayette Regional Airport has ICAO code KLFT.
  Fact 1.2: Lafayette Regional Airport has FAA LID LFT.
  Fact 1.3: Lafayette Regional Airport is a public airport.
  Fact 1.4: Lafayette Regional Airport is two miles (4 km) southeast of Lafayette.
  Fact 1.5: Lafayette Regional Airport is in Lafayette Parish, Louisiana, United States.

Retrieved items:
<item 1>
Raleigh Executive Jetport
Raleigh Exec: The Raleigh Executive Jetport @ Sanford-Lee County or Raleigh Exec Jetport at Sanford-Lee CountyFAA Airport Master Record for TTA (Form 5010 )
(ICAO: KTTA, FAA LID: TTA) is a public use airport located seven nautical miles (8 mi, 13 km) northeast of the central business district of Sanford, a city in
Lee County, North Carolina, United States.

 It is owned by the Sanford-Lee County Regional Airport Authority and was previously known as Sanford-Lee County Regional Airport.

 This airport is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "reliever airport" for Raleigh-Durham
International Airport.
</item 1>

<item 2>
Atlanta South Regional Airport
Henry County Airport (FAA LID: KHMP) , is a public-use county airport located three nautical miles (6 km) west of the central business district of Hampton, a
city in Henry County, Georgia, United States.

 It was known as Clayton County Airport – Tara Field, which was the name still used by the Federal Aviation Administration (FAA) and the Georgia Department of
Transportation (GDOT) until approval of the Atlanta South Regional Airport name.

 The airport was renamed Atlanta South Regional Airport, which was approved by the airport board of commissioners in December 2011, and was approved by the GDOT
and the FAA before it went into effect.
</item 2>

<item 3>
Wilmington International Airport
Wilmington International Airport (IATA: ILM, ICAO: KILM, FAA LID: ILM) is a public airport located just north of Wilmington, North Carolina, in unincorporated
Wrightsboro, Cape Fear Township, New Hanover County.
</item 3>

<item 4>
Brunswick Old Town Historic District
Brunswick Old Town Historic District is a historic district in Brunswick, Georgia.

 It was added to the National Register of Historic Places on April 26, 1979 and includes an area bounded by 1st Street, Bay Street, New Bay Street, H Street,
and Cochran Street (4th Ave. and G St., according to one source).

 Brunswick is one of Georgia's two deep-water ports and is the mainland city associated with the Golden Isles of Georgia, at the junction of I-95 and US 82.
</item 4>

<item 5>
Atlantic Southeast Airlines Flight 2311
Atlantic Southeast Airlines Flight 2311 was a regularly scheduled commuter flight from Hartsfield–Jackson Atlanta International Airport to Glynco Jetport (since
renamed Brunswick Golden Isles Airport) in Brunswick, Georgia on April 5, 1991.

 The flight, operated using a twin-turboprop Embraer EMB 120 Brasilia, crashed just north of Brunswick while approaching the airport for landing.

 All 23 people aboard the plane were killed, including passengers Sonny Carter and John Tower.

 Four years later, another Embraer Brasilia of ASA crashed in the Georgia countryside in similar circumstances, with nine fatalities.
</item 5>

<item 6>
The entries describe U.S. and Saudi airports and authorities: Atlanta South (formerly Tara Field); remote Yakutat, served through Essential Air Service;
Wilmington, NC; Pennsylvania’s SARAA, overseeing four airports; Ta’if, a regional airport with international flights; Raleigh Exec, a reliever; Texarkana,
serving general aviation and American Eagle; Pensacola, despite its name, without direct international flights; Wilmington, Delaware; Columbus (formerly Port
Columbus); Amarillo, renamed for
</item 6>

<item 7>
Colonel's Island Railroad
In the late 1960s, the State of Georgia started an improvement project for the port at Brunswick, Georgia.

 In this project, the Colonel's Island Railroad (reporting mark CISD) was created as a part of the Georgia Ports Authority.

 The CISD operated 33 miles of track in and around the Brunswick area.

 In 1998, the railroad sold most of its assets and the Golden Isles Terminal Railroad began operating on the line.

 The Ports Authority retained ownership of the track, but the CISD was disbanded.
</item 7>

<item 8>
Jekyll Island Airport
Jekyll Island Airport is a small general aviation airport located in Jekyll Island, GA.

 It is around 2 miles away from central Jekyll Island, GA.

 Due to its small runway size and the nearby Brunswick Golden Isles Airport, no commercial airlines fly there, but scenic tours of the island fly from there.

 The airport has 3 based aircraft, and around 74 aircraft operations a day.
</item 8>

<item 9>
College of Coastal Georgia
The College of Coastal Georgia (also known as CCGA) is a public college located at historical Brunswick, Georgia, United States and the surrounding historical
Golden Isles.

 The College was established in 1961 and opened in 1964, making it one of Georgia's newest state colleges.

 The college transitioned from a two-year community college into a four-year comprehensive institution and conferred its first baccalaureate degrees on May 7,
2011.
</item 9>

<item 10>
Brunswick–Altamaha canal
The Brunswick–Altamaha Canal was a 12-mile-long canal built to connect the Altamaha River to the city of Brunswick, Georgia at the Turtle River to transport
goods from Brunswick's port to areas farther north and inland.

 It included locks on both ends of the canal.

 The canal was originally proposed in 1798 and after two failed charters (1826 and 1830), construction was started in 1836 by Thomas Butler King.

 The project was estimated to cost $450,000.

 The canal was finished and opened in 1854; however, by that time the canal was obsolete because of new railroads.

 The canal was closed by 1860.

 The Columbian mammoth was discovered during the construction of the canal.
</item 10>

<item 11>
Albany International Airport
Albany International Airport (IATA: ALB, ICAO: KALB, FAA LID: ALB) is a public airport seven miles (11 km) northwest of Albany, in Albany County, New York,
United States.

 It is owned by the Albany County Airport Authority.
</item 11>

<item 12>
Brainerd Lakes Regional Airport
Brainerd Lakes Regional Airport (IATA: BRD, ICAO: KBRD, FAA LID: BRD) is a public use airport located three nautical miles (6 km) northeast of the central
business district of Brainerd, a city in Crow Wing County, Minnesota, United States.

 The airport is owned by the city and county.

 It is mostly used for general aviation but is also served by one commercial airline.
</item 12>

<item 13>
GoJet Airlines
GoJet Airlines LLC is a company headquartered in Bridgeton, Missouri, United States.

 Wholly owned by Trans States Holdings, it has 1670 employees.

 It operates commuter feeder services under the United Express and Delta Connection names.

 Go Jet Airlines has crew bases at Lambert-Saint Louis International Airport, O'Hare International Airport, Denver International Airport, and Raleigh-Durham
International Airport.

 Flights are currently operated out of United's hubs at O'Hare International Airport and Denver International Airport, as well as Lambert-Saint Louis
International Airport.

 GoJet's Delta Connection flights currently operate out of Lambert-Saint Louis International Airport , Detroit Metropolitan Airport and Raleigh-Durham
International Airport.

 Its call sign "Lindbergh" is named after aviation pioneer Charles Lindbergh, who flew the "Spirit of St. Louis" solo across the Atlantic Ocean in 1927, the
first person to do so.
</item 13>

<item 14>
Brunswick Golden Isles Airport
Brunswick Golden Isles Airport (IATA: BQK, ICAO: KBQK, FAA LID: BQK) , previously known as Glynco Jetport, is a county-owned public-use airport located five
nautical miles (9 km) north of the central business district of Brunswick, a city in Glynn County, Georgia, United States.

 It is mostly used for general aviation, but is also served by one commercial airline.
</item 14>

<item 15>
Brunswick Golden Isles Airport (BQK/KBQK), formerly Glynco Jetport, is a county-owned airport north of Brunswick, serving mainly general aviation and one
airline. Brunswick’s Old Town Historic District entered the National Register in 1979. The Golden Isles comprise St. Simons, Sea, Jekyll, and Little St. Simons
islands, plus Brunswick. Jekyll Island Airport supports general aviation and scenic tours, with no commercial service. The Colonel’s Island Railroad operated
</item 15>

<item 16>
Golden Isles of Georgia
The Golden Isles of Georgia are a group of four barrier islands and the mainland port city of Brunswick on the 100-mile-long coast of the U.S. state of Georgia
on the Atlantic Ocean.

 They include St. Simons Island, Sea Island, Jekyll Island, Little St. Simons Island, and Historic Brunswick.
</item 16>

<item 17>
Brainerd Lakes Regional Airport is a city- and county-owned, general-aviation airport near Brainerd, Minnesota, with one commercial airline. Grand Sky,
established in 2015 at Grand Forks Air Force Base, is a 217-acre UAS business park with runway access. Grand Forks Municipal Airport closed after World War II
and became urban land; Grand Forks International Airport serves the area and offers customs but no scheduled international flights. Nearby Emerado had 414
residents in
</item 17>

<item 18>
Lafayette Regional Airport
Lafayette Regional Airport (IATA: LFT, ICAO: KLFT, FAA LID: LFT) is a public airport two miles (4 km) southeast of Lafayette, in Lafayette Parish, Louisiana,
United States.

 It is independently owned and operated.
</item 18>

<item 19>
Register Cliff, Wyoming, was an Oregon Trail landmark where emigrants carved names; roughly 500,000 used western trails from 1843–1869. Lafayette Regional
Airport serves Lafayette, Louisiana. Northern California TRACON manages regional air traffic, including major Bay Area and Sacramento airports. Blue Origin
tests New Shepard at Corn Ranch, Texas. Nevada’s Groom Lake is a dry lake and Area 51 runway site; nearby Rachel is known for UFO tourism, and Groom Range rises
to
</item 19>

<item 20>
Wilmington Airport (Delaware)
Wilmington Airport (IATA: ILG) (also known as Wilmington/Philadelphia Regional Airport, New Castle County Airport, or New Castle Airport) is an airport located
in unincorporated New Castle County, Delaware near Wilmington, Delaware.

 Owned by the Delaware River and Bay Authority, it is five miles (8 km) south of Wilmington and about 30 miles (50 km) from Philadelphia.

 It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in which it is categorized as a non-hub
primary commercial service facility.
</item 20>
=== END ITEM id=3353d0d3328030c7 ===

=== ITEM id=54d5dc80e1797454 ===
Gold sentences and facts:
Sentence 0: The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in certain tasks in the kitchen .
  Fact 0.0: The concept was developed by Georges Auguste Escoffier.
  Fact 0.1: The structured team system delegates responsibilities to different individuals.
  Fact 0.2: The individuals who receive delegated responsibilities specialize in certain tasks in the kitchen.

Retrieved items:
<item 1>
List of Marvel Comics characters: B
Roekel 's men acquired the bodies . The corpses were perfect specimens : intact and filled with the lethal bio-weapon gas mixture , their flesh was still alive
. Elements of the hundred man platoon were combined with a single consciousness - the consciousness of the former platoon 's commanding officer , Rick Landau .
Brigade is capable of firing a variety of plasma bolts / ammunition from his hands and shoulders . Using this power , combined with his high rate - of - fire he
can decimate even the strongest opponents quickly and with ease . But , being a work in progress , certain mental ' irregularities ' had not been perfected .
Brigade was prone to fits of dissociative identity seizures where any number of his former teammates ' personalities broke out , rejecting the singular identity
. Besides this , Brigade is the ultimate warrior . During the imperfect invasion of New York City , Brigade encountered and fought against Wolverine . He
defeated Wolverine and later on was toppled by Iron Man during a raid on Van Roekel headquarters where all the other mutant specimens were being held in
captivity .
</item 1>

<item 2>
Dance
Members of the court nobility took part as performers . During the reign of Louis XIV , himself a dancer , dance became more codified . Professional dancers
began to take the place of court amateurs , and ballet masters were licensed by the French government . The first ballet dance academy was the Académie Royale
de Danse ( Royal Dance Academy ) , opened in Paris in 1661 . Shortly thereafter , the first institutionalized ballet troupe , associated with the Academy , was
formed ; this troupe began as an all - male ensemble but by 1681 opened to include women as well . 20th century concert dance brought an explosion of innovation
in dance style characterized by an exploration of freer technique . Early pioneers of what became known as modern dance include Loie Fuller , Isadora Duncan ,
Mary Wigman and Ruth St. Denis . The relationship of music to dance serves as the basis for Eurhythmics , devised by Emile Jaques - Dalcroze , which was
influential to the development of Modern dance and modern ballet through artists such as Marie Rambert .
</item 2>

<item 3>
Pencil
Their concept involved the hollowing out of a stick of juniper wood . Shortly thereafter , a superior technique was discovered : two wooden halves were carved ,
a graphite stick inserted , and the halves then glued together -- essentially the same method in use to this day . New pencils from graphite powder , and
graphite and clay The first attempt to manufacture graphite sticks from powdered graphite was in Nuremberg , Germany , in 1662 . It used a mixture of graphite ,
sulphur , and antimony . English and German pencils were not available to the French during the Napoleonic Wars ; France , under naval blockade imposed by Great
Britain , was unable to import the pure graphite sticks from the British Grey Knotts mines -- the only known source in the world . France was also unable to
import the inferior German graphite pencil substitute . It took the efforts of an officer in Napoleon 's army to change this . In 1795 , Nicolas - Jacques Conté
discovered a method of mixing powdered graphite with clay and forming the mixture into rods that were then fired in a kiln . By varying the ratio of graphite to
clay , the hardness of the graphite rod could also be varied .
</item 3>

<item 4>
Brigade de cuisine
Brigade de cuisine - wikipedia Brigade de cuisine Jump to : navigation , search Brigade de cuisine ( French : ( bʁiɡad də kɥizin ) , kitchen brigade ) is a
system of hierarchy found in restaurants and hotels employing extensive staff , commonly referred to as `` kitchen staff '' in English - speaking countries .
The concept was developed by Georges Auguste Escoffier . This structured team system delegates responsibilities to different individuals who specialize in
certain tasks in the kitchen . Contents ( hide ) 1 List of positions 2 See also 3 Notes 4 References List of positions ( edit ) This is an exhaustive list of
the different members of the kitchen brigade system . Only the largest of establishments would have an extensive staff of this size . As noted under some titles
, certain positions are combined into other positions when such a large staff is unnecessary . Note : Despite the use of chef in English as the title for a cook
, the word actually means `` chief '' or `` head '' in French . Similarly , cuisine means `` kitchen '' , but also refers to food or cooking generally , or a
type of food or cooking .
</item 4>

<item 5>
History of capitalism
The authors noted most for establishing the English mercantilist system include Gerard de Malynes and Thomas Mun , who first articulated the Elizabethan System
. The latter 's England 's Treasure by Forraign Trade , or the Balance of our Forraign Trade is The Rule of Our Treasure gave a systematic and coherent
explanation of the concept of balance of trade . It was written in the 1620s and published in 1664 . Mercantile doctrines were further developed by Josiah Child
. Numerous French authors helped to cement French policy around mercantilism in the 17th century . French mercantilism was best articulated by Jean - Baptiste
Colbert ( in office , 1665 -- 1683 ) , although his policies were greatly liberalised under Napoleon . Doctrines ( edit ) Under mercantilism , European
merchants , backed by state controls , subsidies , and monopolies , made most of their profits from the buying and selling of goods .
</item 5>

<item 6>
History of capitalism
Free trade and globalization ( edit ) At the height of the First French Empire , Napoleon sought to introduce a `` continental system '' that would render
Europe economically autonomous , thereby emasculating British trade and commerce . It involved such stratagems as the use of beet sugar in preference to the
cane sugar that had to be imported from the tropics . Although this caused businessmen in England to agitate for peace , the government was able to persevere ,
in part because the United Kingdom was well into the industrial revolution . The war had the opposite effect -- it stimulated the growth of certain industries
like pig - iron output , which was just 68,000 tons in 1788 and soared to 244,000 tons by 1806 . 19th century Great Britain become the first global economic
superpower , because of superior manufacturing technology and improved global communications such as steamships and railroads . In 1817 , David Ricardo , James
Mill and Robert Torrens showed that free trade would benefit the industrially weak as well as the strong , in the famous theory of comparative advantage .
</item 6>

<item 7>
Bed
So much gold was used that the velvet scarcely showed . Napoleon I 's bed In the 18th century feather pillows were first used as coverings in Germany , which in
the fashions of the bed and the curious etiquette connected with the bedchamber followed France for the most part . The beds were a la duchesse , but in France
itself there was great variety both of name and shape . The custom of the `` bed of justice '' upon which the king of France reclined when he was present in
parliament , the princes being seated , the great officials standing , and the lesser officials kneeling , was held to denote the royal power even more than the
throne . Louis XI is credited with its first use and the custom lasted till the end of the monarchy . In the chambre de parade , where the ceremonial bed was
placed , certain persons , such as ambassadors or great lords , whom it was desired to honour , were received in a more intimate fashion than the crowd of
courtiers . At Versailles women received their friends in their beds , both before and after childbirth , during periods of mourning , and even directly after
marriage -- in fact in any circumstances which were thought deserving of congratulation or condolence .
</item 7>

<item 8>
Drawing
The centuries have produced a canon of notable artists and draftsmen , each with their own distinct language of drawing , including : 14th , 15th and 16th :
Leonardo da Vinci Albrecht Dürer Hans Holbein the Younger Michelangelo Pisanello Raphael 17th : Claude Jacques de Gheyn II Guercino Nicolas Poussin Rembrandt
Peter Paul Rubens Pieter Saenredam 18th : François Boucher Jean - Honoré Fragonard Giovanni Battista Tiepolo Antoine Watteau 19th : Aubrey Beardsley Paul
Cézanne Jacques - Louis David Honoré Daumier Edgar Degas Théodore Géricault Francisco Goya Jean - Auguste - Dominique Ingres Pierre - Paul Prud'hon Odilon Redon
John Ruskin Georges Seurat Henri de Toulouse - Lautrec Vincent van Gogh 20th : Max Beckmann Jean Dubuffet M.C.
</item 8>

<item 9>
Brigade de cuisine
Chef de cuisine ( kitchen chef ; literally `` chief of kitchen '' ) is responsible for overall management of kitchen ; supervises staff , creates menus and new
recipes with the assistance of the restaurant manager , makes purchases of raw food items , trains apprentices , and maintains a sanitary and hygienic
environment for the preparation of food . Sous - chef de cuisine ( deputy / second kitchen chef ; literally `` subchief '' ) receives orders directly from the
chef de cuisine for the management of the kitchen , and often serves as the representative when the chef de cuisine is not present . Saucier ( saucemaker /
sauté cook ) prepares sauces and warm hors d'oeuvres , completes meat dishes , and in smaller restaurants , may work on fish dishes and prepare sautéed items .
This is one of the most respected positions in the kitchen brigade . Chef de partie ( senior chef ; literally `` chief of party '' ; party used here as a group
, in the sense of a military detail ) is responsible for managing a given station in the kitchen , specializing in preparing particular dishes there . Those who
work in a lesser station are commonly referred to as a demi - chef .
</item 9>

<item 10>
Brigade de cuisine
tempus n ° 359 ) , 2010 , 381 pages . ISBN 978 - 2 - 262 - 03318 - 7 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Brigade_de_cuisine&oldid=783032044 '' Categories : Food services occupations Restaurant terminology Culinary
terminology Hidden categories : Use dmy dates from April 2011 Talk Contents About Wikipedia Deutsch Español Français Italiano Magyar 日本 語 Shqip Edit links This
page was last edited on 30 May 2017 , at 18 : 15 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 10>

<item 11>
Battles of Saratoga
'' . Retrieved 9 October 2014 . George Washington 1st President of the United States , 1789 -- 1797 Senior Officer of the Army , 1798 -- 1799 Commander - in -
Chief of the Continental Army , 1775 -- 1783 Second Continental Congress , 1775 First Continental Congress , 1774 Military career Revolutionary War Military
career French and Indian War Jumonville Glen Battle of Fort Necessity Forbes Expedition Washington and the American Revolution Commander - in - chief ,
Continental Army Aides - de-Camp Washington 's headquarters Boston campaign Siege of Boston New York and New Jersey campaign Delaware River crossing Battle of
Trenton Philadelphia campaign Battle of Brandywine Battle of Germantown Battle of White Marsh Valley Forge Battle of Monmouth Battles of Saratoga Sullivan
Expedition Yorktown campaign Siege of Yorktown Culper spy ring Newburgh Conspiracy Newburgh letter Badge of Military Merit Purple Heart Washington Before Boston
Medal Horses : Nelson and Blueskin Other U.S.
</item 11>

<item 12>
Bed
During the 17th century this curious custom became general , perhaps to avoid the tiresome details of etiquette . Portable beds were used in high society in
France till the end of the Ancien Régime . The earliest of which mention has been found belonged to Charles the Bold . They had curtains over a light framework
, and were in their way as fine as the stationary beds . Iron beds appear in the 18th century ; the advertisements declare them as free from the insects which
sometimes infested wooden bedsteads . Elsewhere , there was also the closed bed with sliding or folding shutters , and in England -- where beds were commonly
quite simple in form -- the four poster was the usual citizen 's bed until the middle of the 19th century . Bed sizes Main article : Bed size Bed sizes vary
considerably around the world , with most countries having their own standards and terminology . While the `` double '' size appears to be standard among
English speaking countries , based on the imperial measurement of 4 ft 6 in by 6 ft 3 in ( 137 cm x 190 cm ) , the sizes for other bed types tend to vary .
</item 12>

<item 13>
Brigade de cuisine
Those who work in a lesser station are commonly referred to as a demi - chef . Cuisinier ( cook ) is an independent position , usually preparing specific dishes
in a station ; may also be referred to as a cuisinier de partie . Commis ( junior cook ) also works in a specific station , but reports directly to the chef de
partie and takes care of the tools for the station . Apprenti ( e ) ( apprentice ) are often students gaining theoretical and practical training in school and
work experience in the kitchen . They perform preparatory work and / or cleaning work . Plongeur ( dishwasher or kitchen porter ) cleans dishes and utensils ,
and may be entrusted with basic preparatory jobs . Marmiton ( pot and pan washer , also known as kitchen porter ) in larger restaurants , takes care of all the
pots and pans instead of the plongeur . Rôtisseur ( roast cook ) manages a team of cooks that roasts , broils , and deep fries dishes . Grillardin ( grill cook
) in larger kitchens , prepares grilled foods instead of the rôtisseur .
</item 13>

<item 14>
Thanksgiving dinner
New York : Lantern Books . p. 53 . ISBN 978 - 1 - 930051 - 88 - 1 . Jump up ^ Smith , Kathy M. ( 2001 ) . Gold Medal CCC Company 1538 : A Documentary . Paducah
, KY : Turner Pub. Co. p. 98 . ISBN 978 - 1 - 56311 - 642 - 1 . Jump up ^ `` The Project Gutenberg eBook of The White House Cookbook , by Mrs. F.L. Gillette &
Hugo Ziemann '' . Gutenberg.org. 2004 - 11 - 02 . Retrieved 2014 - 02 - 13 . Jump up ^ FOOD : Decontrolled . Time ( June 23 , 1947 ) . Retrieved March 27 , 2018
. Jump up ^ Humes , Michele ( November 23 , 2009 ) . `` The Way We Ate : The Year Harry Truman Passed on Pumpkin Pie '' . Diner 's Journal . The New York Times
. Retrieved November 17 , 2017 .
</item 14>

<item 15>
Brigade de cuisine
6 June 2014 . Retrieved 3 May 2017 . Jump up ^ `` The Kitchen Brigade - Lucky Peach '' . 28 October 2015 . Retrieved 3 May 2017 . ^ Jump up to : Dominé , 32 . ^
Jump up to : Dominé , 33 . ^ Jump up to : The Culinary Institute of America , 8 . References ( edit ) Dominé , André ( ed . ) . Culinaria France . Cologne :
Könemann Verlagsgesellschaft mbh , 1998 . ISBN 978 - 3 - 8331 - 1129 - 7 The Culinary Institute of America ( 2006 ) . The Professional Chef ( 8th ed . ) .
Hoboken , New Jersey : John Wiley & Sons . ISBN 978 - 0 - 7645 - 5734 - 7 . Patrick Rambourg , Histoire de la cuisine et de la gastronomie françaises , Paris ,
Ed . Perrin ( coll . tempus n ° 359 ) , 2010 , 381 pages .
</item 15>

<item 16>
Philippe Petit
Petit and his crew gained entry into the towers several times and hid in upper floors and on the roofs of the unfinished buildings in order to study security
measures , in addition to analyzing the construction and identifying places to anchor the wire and cavalletti . Using his own observations , drawings , and
Moore 's photographs , Petit constructed a scale model of the towers in order to design the needed rigging to prepare for the wire walk . Working from an ID of
an American who worked in the building , Petit made fake identification cards for himself and his collaborators ( claiming that they were contractors who were
installing an electrified fence on the roof ) to gain access to the buildings . Prior to this , Petit had carefully observed the clothes worn by construction
workers and the kinds of tools they carried . He also took note of the clothing of office workers so that some of his collaborators could pose as white collar
workers . He observed what time the workers arrived and left , so he could determine when he would have roof access . As the target date of his `` coup ''
approached , he claimed to be a journalist with Metropolis , a French architecture magazine , so that he could gain permission to interview the workers on the
roof .
</item 16>

<item 17>
Brigade de cuisine
Confiseur in larger restaurants , prepares candies and petits fours instead of the pâtissier . Glacier in larger restaurants , prepares frozen and cold desserts
instead of the pâtissier . Décorateur in larger restaurants , prepares show pieces and specialty cakes instead of the pâtissier . Boulanger ( baker ) in larger
restaurants , prepares bread , cakes , and breakfast pastries instead of the pâtissier . Boucher ( butcher ) butchers meats , poultry , and sometimes fish ; may
also be in charge of breading meat and fish items . Aboyeur ( announcer / expediter ) takes orders from the dining room and distributes them to the various
stations ; may also be performed by the sous - chef de partie . Communard prepares the meal served to the restaurant staff . Garçon de cuisine ( literally ``
kitchen boy '' ) in larger restaurants , performs preparatory and auxiliary work for support . See also ( edit ) Food portal Auguste Escoffier Chef List of
restaurant terminology Maître d'hôtel , a front of house head Notes ( edit ) Jump up ^ `` Escoffier Kitchen Brigade System Then and Now '' .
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
DNA
Archives de Biologie ( in Italian ) . 44 : 519 -- 576 . Jump up ^ Burian R ( 1994 ) . `` Jean Brachet 's Cytochemical Embryology : Connections with the
Renovation of Biology in France ? '' . In Debru C , Gayon J , Picard JF . Les sciences biologiques et médicales en France 1920 - 1950 ( PDF ) . Cahiers pour
I'histoire de la recherche. 2 . Paris : CNRS Editions . pp. 207 -- 220 . Jump up ^ See : Astbury WT , Bell FO ( 1938 ) . `` Some recent developments in the
X-ray study of proteins and related structures '' ( PDF ) . Cold Spring Harbor Symposia on Quantitative Biology . 6 : 109 -- 121 . Archived from the original (
PDF ) on 14 July 2014 . Astbury WT ( 1947 ) . `` X-ray studies of nucleic acids '' . Symposia of the Society for Experimental Biology ( 1 ) : 66 -- 76 .
</item 19>

<item 20>
Battles of Saratoga
French aid Once news of Burgoyne 's surrender reached France , King Louis XVI decided to enter into negotiations with the Americans that resulted in a formal
Franco - American alliance and French entry into the war . This moved the conflict onto a global stage . As a consequence , Britain was forced to divert
resources used to fight the war in North America to theaters in the West Indies and Europe , and rely on what turned out to be the chimera of Loyalist support
in its North American operations . Being defeated by the British in the French and Indian War more than a decade earlier , France found an opportunity of
revenge by aiding the colonists throughout the Revolutionary War . Prior to the Battle of Saratoga , France did n't fully aid the colonists . However , after
the Battles of Saratoga were conclusively won by the colonists , France realized that the Americans had the hope of winning the war , and began fully aiding the
colonists by sending soldiers , donations , loans , military arms , and supplies .
</item 20>
=== END ITEM id=54d5dc80e1797454 ===

=== ITEM id=24b807199c88fa89 ===
Gold sentences and facts:
Sentence 0: Nelson Algren (March 28, 1909 – May 9, 1981) was an American writer.
  Fact 0.0: Nelson Algren was born March 28, 1909.
  Fact 0.1: Nelson Algren died May 9, 1981.
  Fact 0.2: Nelson Algren was an American writer.
Sentence 1: Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
  Fact 1.0: Nathanael West was born Nathan Weinstein.
  Fact 1.1: Nathanael West was born October 17, 1903.
  Fact 1.2: Nathanael West died December 22, 1940.
  Fact 1.3: Nathanael West was an American author.
  Fact 1.4: Nathanael West was an American screenwriter.
  Fact 1.5: Nathanael West was an American satirist.

Retrieved items:
<item 1>
James F. Light
James F. Light was an American literary scholar, university vice president, and provost.

 During his academic career, he helped revive the works of satirist Nathanael West, with the first book length critical study of his work, "Nathanael West: An
Interpretive Study", (Northwestern Univ.

 Press, 1961).

 He was also the leading authority on John William De Forest, the early American realist whose work he critiqued in "John William De Forest" (Twayne Pub.,
1965), and he wrote extensively on J. D. Salinger, Robert Penn Warren and others.
</item 1>

<item 2>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 2>

<item 3>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 3>

<item 4>
Andrew Glaze
Andrew Glaze (April 21, 1920 – February 7, 2016) was an American poet, playwright and novelist.

 Much of Glaze's poetry reflects his coming of age in the South, and his eventual return there.

 He also lived and wrote in New York City for 31 years.

 In New York City he became part of a circle of poets that included Oscar Williams, Norman Rosten, John Ciardi and William Packard.
</item 4>

<item 5>
Gunnar Nelson (musician)
Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
</item 5>

<item 6>
Nathanael West
Nathanael West (born Nathan Weinstein; October 17, 1903 – December 22, 1940) was an American author, screenwriter and satirist.
</item 6>

<item 7>
Chicago: City on the Make
Chicago: City on the Make is an essay by Nelson Algren published in 1951.

 Initially greeted with scorn by critics and newspaper editors in the city of its gaze (The "Chicago Daily News" famously called it a "Case for Ra(n)t
Control"), it is now widely regarded by scholars as the definitive prose portrait of the city of Chicago, although it has never rivaled the literary status of
Carl Sandburg's 1916 poem "Chicago."

 Algren leans heavily on the imagery and themes developed by Sandburg, to whom Algren dedicated the book.

 Curiously, he also quietly leans upon a poem about New York called "The City" by Ben Maddow, from whom Algren lifted powerful images of urban life.

 Subsequent portraits of Chicago, such as Studs Terkel's 1985 "Chicago", have likewise leaned heavily upon Algren's work.
</item 7>

<item 8>
The Man with the Golden Arm (novel)
The Man with the Golden Arm is a novel by Nelson Algren, published by Doubleday in November 1949.

 One of the seminal novels of post-World War II American letters, "The Man with the Golden Arm" is widely considered Algren's greatest and most enduring work.

 It won the National Book Award in 1950.
</item 8>

<item 9>
A Walk on the Wild Side
A Walk on the Wild Side is a 1956 novel by Nelson Algren, most often quoted as the source for Algren's "three rules of life": "Never play cards with a man
called Doc.

 Never eat at a place called Mom's.

 Never sleep with a woman whose troubles are worse than your own."
</item 9>

<item 10>
Romeo Nelson
Iromeio "Romeo" Nelson (March 12, 1902 – May 17, 1974) was an American boogie woogie pianist whose recordings from 1929 are regarded as some of the finest, and
certainly the fastest, boogie woogie showpieces on record.
</item 10>

<item 11>
Anaïs Nin
Anaïs Nin (] ; born Angela Anaïs Juana Antolina Rosa Edelmira Nin y Culmell; February 21, 1903 – January 14, 1977) was an essayist and memoirist born to Cuban
parents in France, where she was also raised.

 She spent some time in Spain and Cuba, but lived most of her life in the United States, where she became an established author.

 She wrote journals (which span more than 60 years, beginning when she was 11 years old and ending shortly before her death), novels, critical studies, essays,
short stories, and erotica.

 A great deal of her work, including "Delta of Venus" and "Little Birds", was published posthumously.
</item 11>

<item 12>
Haniel Long
Haniel Clark Long (March 9, 1888 – October 17, 1956) was an American poet, novelist, publisher and academic.

 He is best known for his novella, "Interlinear to Cabeza de Vaca" (1936), a fictionalized account of the true story of a Spanish conquistador in 16th century
North America.
</item 12>

<item 13>
Nelson Algren
Nelson Algren (March 28, 1909 – May 9, 1981) was an American writer.

 He may be best known for "The Man with the Golden Arm", a 1949 novel that won the National Book Award and was adapted as a 1955 film of the same name.
</item 13>

<item 14>
The Man with the Golden Arm
The Man with the Golden Arm is a 1955 American drama film with elements of film noir, based on the novel of the same name by Nelson Algren, which tells the
story of a drug addict who gets clean while in prison, but struggles to stay that way in the outside world.

 Although the addictive drug is never identified in the film, according to the American Film Institute "most contemporary and modern sources assume that it is
heroin", in contrast to Algren's book which named the drug as morphine.

 The film stars Frank Sinatra, Eleanor Parker, Kim Novak, Arnold Stang and Darren McGavin.

 It was adapted for the screen by Walter Newman, Lewis Meltzer and Ben Hecht (uncredited), and directed by Otto Preminger.

 The film's initial release sparked controversy due to its serious, in-depth treatment of the then-taboo subject of drug addiction.
</item 14>

<item 15>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 15>

<item 16>
Bernard Malamud
Bernard Malamud (April 26, 1914 – March 18, 1986) was an American novelist and short story writer.

 Along with Saul Bellow and Philip Roth, he was one of the best known American Jewish authors of the 20th century.

 His baseball novel, "The Natural", was adapted into a 1984 film starring Robert Redford.

 His 1966 novel "The Fixer" (also filmed), about antisemitism in Tsarist Russia, won both the National Book Award and the Pulitzer Prize.
</item 16>

<item 17>
Wild Fire (novel)
Wild Fire is a 2006 novel by American author, Nelson DeMille.

 It is the fourth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to Night Fall and takes place approximately one year later.

 Wild Fire is followed by DeMille’s 2010 novel, The Lion.
</item 17>

<item 18>
Albert Camus
Albert Camus (] ; 7 November 1913 – 4 January 1960) was a French philosopher, author, and journalist.

 His views contributed to the rise of the philosophy known as absurdism.

 He wrote in his essay "The Rebel" that his whole life was devoted to opposing the philosophy of nihilism while still delving deeply into individual freedom.

 He won the Nobel Prize in Literature in 1957.
</item 18>

<item 19>
Nelson DeMille
Nelson Richard DeMille (born August 23, 1943) is an American author of action adventure and suspense novels.

 His novels include "Plum Island", "The Charm School", and "The Gold Coast".

 DeMille has also written under the pen names Jack Cannon, Kurt Ladner, Ellen Kay and Brad Matthews.
</item 19>

<item 20>
Vann Nath
Vann Nath (Khmer: វ៉ាន់ណាត ; 1946 – September 5, 2011) was a Cambodian painter, artist, writer, and human rights activist who was one of a diverse group of
writers from 22 countries to receive the prestigious Lillian Hellman/Hammett Award, which recognizes courage in the face of political persecution—which he faced
during the Khmer Rouge.

 He was the eighth Cambodian to win the award since 1995.
</item 20>
=== END ITEM id=24b807199c88fa89 ===

=== ITEM id=1e9a88d6d6674223 ===
Gold sentences and facts:
Sentence 0: Catfish and the Bottlemen are a British rock band, formed in Llandudno, Wales in 2007.
  Fact 0.0: Catfish and the Bottlemen are a British rock band.
  Fact 0.1: Catfish and the Bottlemen were formed in Llandudno, Wales.
  Fact 0.2: Catfish and the Bottlemen were formed in 2007.
Sentence 1: The Lumineers are an American folk rock/Americana band based in Denver, Colorado.
  Fact 1.0: The Lumineers are an American folk rock/Americana band.
  Fact 1.1: The Lumineers are based in Denver, Colorado.
Sentence 2:  Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.
  Fact 2.0: Schultz and Fraites began writing together in 2005.
  Fact 2.1: Schultz and Fraites began performing together in 2005.
  Fact 2.2: Schultz and Fraites began writing together in Ramsey, New Jersey.
  Fact 2.3: Schultz and Fraites began performing together in Ramsey, New Jersey.
Sentence 3:  The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.
  Fact 3.0: The Lumineers emerged as one of the most popular folk rock/Americana artists.
  Fact 3.1: The Lumineers emerged during the revival of folk rock and Americana genres.
  Fact 3.2: The Lumineers emerged during the growing popularity of folk rock and Americana in the 2010s.

Retrieved items:
<item 1>
The Pilgrims (band)
The Pilgrims are an alternative rock band from Windsor, Vermont.

 Seven Days contributor Dan Bolles compared their style to alt-punk and indie rock, while John Powell, writing for www.angelica-music.com, has likened them to
rock and roll bands from the 1960s and 1970s.

 They are part of the Windsor, VT music collective What Doth Life, which has released albums by The Pilgrims, Giant Travel Avant Garde, Derek and The Demons,
Carton, and Luke Chrisinger.
</item 1>

<item 2>
The Ride Tour
The Ride Tour is the ongoing second concert tour by English indie rock band Catfish and the Bottlemen, in support of the group's second studio album "The Ride".

 The tour was announced in February 2016 and began on 4 April 2016, in Glasgow, United Kingdom at the O2 Academy Glasgow.

 The tour is planned to travel across Europe and North America with a total of 50 shows planned so far.

 On 22 February 2016, the band announced an April 2016 stint of shows in UK, including Glasgow, Halifax, Southend On Sea, Doncaster, London and Brighton.

 The band will also headline several festivals across the UK throughout the summer, including Liverpool's 'Sound City' in May 2016, Bristol's Summer Series in
July 2016 and Manchester's Castlebowl in July 2016.

 On 14 March 2016 it was announced that the band will play several dates in North America in June 2016.
</item 2>

<item 3>
Hole (band)
Hole was an American alternative rock band that formed in Los Angeles, California in 1989 by singer and guitarist Courtney Love and lead guitarist Eric
Erlandson.

 The band had a revolving line-up of bassists and drummers, their most prolific being drummer Patty Schemel, and bassists Kristen Pfaff (d. 1994) and Melissa
Auf der Maur.
</item 3>

<item 4>
Soundcheck (song)
"Soundcheck" is the eighth single by Welsh indie rock band, Catfish and the Bottlemen.

 The song was the lead single off of their sophomore album, "The Ride".

 The single was a promotional single that was digitally released on 16 February 2016.
</item 4>

<item 5>
Beautiful Decay
Beautiful Decay is the second extended play by Welsh indie rock band, Catfish and the Bottlemen.

 Released on 10 March 2010, the EP contained one song that would later be featured in their debut studio album, "The Balcony".
</item 5>

<item 6>
RPA &amp; The United Nations of Sound
RPA & The United Nations of Sound are a British alternative rock band formed by vocalist Richard Ashcroft, former lead singer of The Verve.

 Ashcroft announced the formation of the band (which is a pseudonym more than a real band) and presented the video of the first single, "Are You Ready?"

, on 18 January 2010 in an exclusive premiere on the "NME" website.

 "Are You Ready?"

 was released only in the UK on 1 April 2010 in a limited edition 12" vinyl.

 On 9 April 2010 the band released a fanclub-only track, "Third Eye (Colombus Circle)".

 In the first two weeks of June Ashcroft and his musicians completed a European tour (Ancona, Paris, Berlin, Cologne, Amsterdam, Manchester and London), then
they played in Tokyo and Osaka on 7–8 August 2010 during the Summer Sonic Festival 2010 and also in Melbourne and Sydney respectively on 30 July and 31 July.

 The band played in Australia also during the Splendour in the Grass Festival in late July.
</item 6>

<item 7>
Lonesome Pine Fiddlers
The Lonesome Pine Fiddlers (1938- 1966) were an early bluegrass band which included such notable "first generation" bluegrass musicians as Ezra Cline, Bobby
Osborne, Paul Williams, Melvin Goins, Charlie Cline, Curly Ray Cline, Larry Richardson and for a short time Jimmy Martin.

 The group was started by Ezra Cline and Curly Ray Cline and was originally named "Cousin Ezra and the Lonesome Pine Fiddlers".

 The Clines came from a large family consisting of musically talented people.

 Ray and Charlie's father, Charlie, was a talented banjo player and the women in the family, Geraldine and Bobbi, were great singers.

 For reasons unknown, Bobbi and Geraldine never joined the band on the road but often joined in at home, especially when notable Country singers, such as Bill
Monroe, Lester Flatt and Earl Scruggs, and Hank Williams, came visiting.

 None of them ever had a music lesson yet excelled on every instrument they touched.
</item 7>

<item 8>
The Brightlights
The Brightlights are a four-piece British indie rock band from Grimsby in North East Lincolnshire.

 They released their debut single, "Inspired By", on 5 November 2007.

 The single was produced by Feeder frontman Grant Nicholas.
</item 8>

<item 9>
Billy Bibby &amp; The Wry Smiles
Billy Bibby & The Wry Smiles are a British indie rock band formed in the autumn of 2015 in the area around Llandudno, North Wales and Chester, UK.

 The band is fronted by Billy Bibby, former lead guitarist and founding member of Catfish and the Bottlemen.

 Bibby parted ways with Catfish and the Bottlemen in the summer of 2014, shortly after co-writing and recording their Platinum selling debut album, "The
Balcony".

 Soon thereafter, Billy Bibby began writing songs and playing acoustic shows in various UK cities in order to test public response to his new music.

 In the spring of 2015, Billy Bibby began seeking musicians to form a new band.

 Auditions were conducted with the help of Simon Jones, formerly of The Verve.

 Band members Rob Jones (lead guitar), Matt Bassy (bass), and Michael Pearce (drums) were selected to form the four-piece ensemble.
</item 9>

<item 10>
Local Natives
Local Natives (previously known as Cavil at Rest) is an American indie rock band based in Silver Lake, Los Angeles, California, United States.

 Their debut album, "Gorilla Manor", was first released in the UK in November 2009, and later released in the US on February 16, 2010.

 The album received mostly positive reviews and debuted in the Billboard 200 and at No. 3 in the New Artist Chart.

 Their second album, "Hummingbird", was released in January 2013.

 Their third album, "Sunlit Youth", was released in September 2016.
</item 10>

<item 11>
Bloc Party
Bloc Party are an English indie rock band, currently composed of Kele Okereke (lead vocals, rhythm guitar, keyboards, sampler), Russell Lissack (lead guitar,
keyboards), Justin Harris (bass guitar, keyboards, saxophones, backing vocals) and Louise Bartle (drums, percussion).

 Former members Matt Tong and Gordon Moakes left the band in 2013 and 2015 respectively.

 Their brand of music, whilst rooted in rock, retains elements of other genres such as electronica and house music.

 The band was formed at the 1999 Reading Festival by Okereke and Lissack.

 They went through a variety of names before settling on Bloc Party in 2003.

 Moakes joined the band after answering an advert in "NME" magazine, while Tong was picked via an audition.

 Bloc Party got their break by giving BBC Radio 1 DJ Steve Lamacq and Franz Ferdinand's lead singer, Alex Kapranos, a copy of their demo "She's Hearing Voices".
</item 11>

<item 12>
The Balcony (album)
The Balcony is the debut studio album by Welsh rock band Catfish and the Bottlemen.

 It was released on 15 September 2014 in the United Kingdom and 15 January 2015 in the United States.

 On 20 March 2015, "The Balcony" was awarded a Gold certification from the British Phonographic Industry.

 The album cover depicts outlines of two headless people pleasuring each other's genitals.

 The illustration is by New York artist Tim Lahan who originally posted it to his Flickr account in 2009 and was subsequently contacted by the band.
</item 12>

<item 13>
Catfish and the Bottlemen
Catfish and the Bottlemen are a British rock band, formed in Llandudno, Wales in 2007.

 Their debut album, "The Balcony", reached number 10 in the UK Albums Chart and achieved Platinum status on 30 December 2016.

 The band have toured in South America, Japan, UK, Europe, North America, and Australia and have featured in a number of festivals including Lollapalooza,
Glastonbury, Latitude, Community festival, Reading and Leeds, T in the Park, Governors Ball and Bonnaroo.

 They won a Brit Award for British Breakthrough act on 24 February 2016.

 On 27 May 2016, they released their second album, "The Ride".
</item 13>

<item 14>
The Lumineers
The Lumineers are an American folk rock/Americana band based in Denver, Colorado.

 The founding members are Wesley Schultz (lead vocals, guitar) and Jeremiah Fraites (drums, percussion).

 Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.

 Cellist and vocalist Neyla Pekarek joined the band in 2010.

 The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.

 The band's stripped back raw sound draws heavily from artists that influenced Schultz and Fraites such as Bruce Springsteen, Bob Dylan and Tom Petty.

 They are known for their energetic live shows and several international hit singles including "Ho Hey”, “Stubborn Love”, “Ophelia” and “Cleopatra”.

 The band has become one of the top touring bands in the U.S. and also sells out shows around the world.
</item 14>

<item 15>
Poco
Poco is an American country rock band originally formed by Richie Furay, Jim Messina and Rusty Young.

 Formed following the demise of Buffalo Springfield in 1968, Poco was part of the first wave of the West Coast country rock genre.

 The title of their first album, "Pickin' Up the Pieces", is a reference to the break-up of Buffalo Springfield.

 Throughout the years Poco has performed in various groupings, and is still active.
</item 15>

<item 16>
The Ride (Catfish and the Bottlemen album)
The Ride is the second studio album by British indie rock band Catfish and the Bottlemen.

 It was released on 27 May 2016 through Capitol Records.
</item 16>

<item 17>
Awolnation
Awolnation is an American alternative rock band, formed and fronted by Aaron Bruno, formerly of Under the Influence of Giants, Home Town Hero, and Insurgence.

 The band is signed to Red Bull Records, and their first EP, "Back from Earth", was released on iTunes on May 18, 2010.

 They released their first studio album, "Megalithic Symphony", on March 15, 2011; it featured their most notable hit, "Sail", which peaked at #17 on the
"Billboard" Hot 100, #4 on the "Billboard" Rock Songs chart, and #5 on the "Billboard" Alternative Songs chart.

 The song has been certified 6× platinum by the RIAA and has sold 5,500,000 copies in the United States.

 As of February 29, 2016, the album has been certified platinum.
</item 17>

<item 18>
Renegades (band)
Renegades were a British rock band (not to be confused with the sixties band "The Renegades"), which started out as a side-project from two members of the band
Feeder, featuring guitarist Grant Nicholas and bassist Taka Hirose, before becoming a pseudonym name for Feeder themselves.

 Nicholas formed Renegades alongside Hirose with Karl Brazil from Ben's Brother, who completed the group and a 4-track EP was then recorded.

 Soon later, Renegades became an alternative name for Feeder at various concerts where they would play an entire show pretending not to be Feeder, but a
different band with the same members.

 If Feeder songs released before the "Renegades" album were to be played, the band would announce that they're covering Feeder songs.

 Grant Nicholas once introduced "Tangerine" as "A cover of a song from a band we know".
</item 18>

<item 19>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 19>

<item 20>
Kathleen (song)
"Kathleen" is the third single by Welsh indie rock band, Catfish and the Bottlemen.

 The song was included in their EP, "Kathleen and the Other Three", and their debut studio album, "The Balcony".

 The single was digitally released on 18 March 2014 as a music video, and on 7 April 2014, the 7-inch version of the single was released.

 The single did not contain a B-side.
</item 20>
=== END ITEM id=1e9a88d6d6674223 ===

=== ITEM id=eedff9d33a81a85f ===
Gold sentences and facts:
Sentence 0: Dragon Ball Z ( ドラゴンボール ゼット , Doragon Bōru Zetto , commonly abbreviated as DBZ ) is the long - running anime sequel to the Dragon Ball TV series , adapted from the final twenty - six volumes of the Dragon Ball manga written by Akira Toriyama . The manga portion of the series debuted in Weekly Shōnen Jump in October 4 , 1988 and lasted until 1995 ; the anime adaptation premiered in Japan on Fuji Television on April 26 , 1989 , taking over its predecessor 's time slot , and ran until its end on January 31 , 1996 , lasting 291 episodes in Japan , and 276 episodes in the United States originally , although all 291 episodes were later broadcast when content from the first 67 episodes was restored .
  Fact 0.0: Dragon Ball Z (ドラゴンボール ゼット, Doragon Bōru Zetto, commonly abbreviated as DBZ) is the long-running anime sequel to the Dragon Ball TV series.
  Fact 0.1: Dragon Ball Z is adapted from the final twenty-six volumes of the Dragon Ball manga written by Akira Toriyama.
  Fact 0.2: The Dragon Ball Z manga portion debuted in Weekly Shōnen Jump in October 4, 1988.
  Fact 0.3: The Dragon Ball Z manga portion lasted until 1995.
  Fact 0.4: The Dragon Ball Z anime adaptation premiered in Japan on Fuji Television on April 26, 1989.
  Fact 0.5: The Dragon Ball Z anime adaptation took over its predecessor's time slot.
  Fact 0.6: The Dragon Ball Z anime adaptation ended on January 31, 1996.
  Fact 0.7: The Dragon Ball Z anime adaptation lasted 291 episodes in Japan.
  Fact 0.8: The Dragon Ball Z anime adaptation originally lasted 276 episodes in the United States.
  Fact 0.9: All 291 Dragon Ball Z episodes were later broadcast, after content from the first 67 episodes was restored.

Retrieved items:
<item 1>
List of Dragon Ball Z episodes
! ブッ 飛べ ヤコン ) April 13 , 1994 October 18 , 2001 224 209 `` A Great Miscalculation ! ! Satan vs. Three Super-Warriors ! ? '' / `` Battle Supreme '' `` Daigosan !
! Satan tai Sannin no Chōsenshi ! ? '' ( 大 誤算 ! ! サタン VS3 人 の 超 戦士 ! ? ) April 20 , 1994 October 22 , 2001 225 210 `` Such Strong Kids ! ! No. 18 's Close Fight
! ? '' / `` Eighteen Unmasks '' `` Tsuyoi ze Chibikko ! ! Jūhachigō Daikusen ! ? '' ( 強い ぜ チビッコ ! ! 18 号 大 苦戦 ! ? )
</item 1>

<item 2>
List of Dragon Ball Z episodes
July 12 , 1989 October 25 , 1996 June 30 , 2005 ( re-dub ) 12 8 `` Catnap on the Serpentine Road Goku Takes a Tumble '' / `` Home For Infinite Losers '' (
Global Training ) `` Hebi no Michi de Inemuri Gokū ga Okkochiru '' ( 蛇 の 道 で い ねむり 悟空 が 落っこちる ) July 19 , 1989 November 1 , 1996 July 4 , 2005 ( re-dub ) 13 8
`` Hands Off ! Yama - sama 's Secret Fruit '' / `` Home For Infinite Losers '' ( Goz and Mez ) `` Te o Dasu na ! Enmasama no Himitsu no Kudamono '' ( 手 を 出す な !
</item 2>

<item 3>
List of Dragon Ball Z episodes
( Saiyan Sized Secret ) `` Ima da Gokū ! Subete o Kaketa Saigo no Ōwaza '' ( いまだ 悟空 ! すべて を 賭け た 最後 の 大 技 ) December 20 , 1989 May 3 , 1997 August 4 , 2005 (
re-dub ) 32 24 `` Battle Power Times Ten ! ! Vegeta 's Great Metamorphosis '' / `` Vegeta ... Saiyan Style ! '' ( Spirit Bomb Away ! ) `` Sentōryoku Jūbai ! !
Bejīta Daihenshin '' ( 戦闘 力 10 倍 ! ! ベジータ 大 変身 ) January 17 , 1990 May 10 , 1997 August 8 , 2005 ( re-dub ) 33 25 `` Do n't Die , Father ! ! This is the Depth
of Gohan 's Power '' / `` Stop Vegeta Now ! ''
</item 3>

<item 4>
List of Dragon Ball Z episodes
? '' ( 炎 の 決勝 ! ! 悟空 か パイクーハン か ! ? ) August 25 , 1993 September 13 , 2001 199 184 `` Do n't Let Victory Get Away ! ! Finish With an Ultra-Fast Kamehame - Ha ''
/ `` Goku vs. Pikkon '' `` Nigasu na Shōri ! ! Kimero Chōhaya Kamehameha '' ( 逃す な 勝利 ! ! 決めろ 超速 かめ はめ 波 ) September 1 , 1993 September 14 , 2001 200 185 ``
Seven Years Since Then ! Starting Today , I 'm a High School Student '' / `` Gohan Goes to High School '' `` Are kara Shichinen ! Kyō kara Boku wa Kōkōsei '' (
あれ から 7 年 !
</item 4>

<item 5>
List of Dragon Ball Z episodes
ジース と バータ が 悟空 を 襲う ) November 14 , 1990 May 23 , 1998 October 10 , 2005 ( re-dub ) 68 54 `` At Last , a Direct Confrontation ! ! Captain Ginyu Takes the Field
'' / `` Ginyu Assault '' `` Tsui ni Chokusetsu Taiketsu ! ! Ginyū Taichō no Odemashi Da '' ( ついに 直接 対決 ! ! ギニュー 隊長 の お で まし だ ) November 21 , 1990 September 13
, 1999 69 55 `` Incredible Force ! ! Did You See Goku 's Full Power ? '' / `` Incredible Force ! '' `` Susamajii Hakuryoku ! ! Mita ka , Gokū no Furu Pawā '' (
凄まじい 迫力 ! !
</item 5>

<item 6>
List of Dragon Ball Z episodes
The series was broadcast in eight separate near - continuous blocks ( 1 - 35 , 36 - 67 , 68 - 107 , 108 - 116 , 117 - 194 , 195 - 237 , 238 - 276 , and 277 -
291 ) , with breaks varying between four months to over a year between each block . In only one instance ( between episodes 194 and 195 ) was there actually
parity between the DVD release and the actual broadcast sequence in terms of the end of one `` season '' and the beginning of the next .
</item 6>

<item 7>
List of Dragon Ball Z episodes
2001 35 -- 67 ( 26 -- 53 edited ) Ginyu Force 000000002000 - 10 - 01 - 0000 October 1 , 2000 68 -- 74 ( 54 -- 60 edited ) Frieza 000000002001 - 12 - 11 - 0000
December 11 , 2001 75 -- 107 ( 61 -- 92 edited ) Garlic Jr . 5 000000002003 - 01 - 21 - 0000 January 21 , 2003 108 -- 117 ( 93 -- 102 edited ) Trunks 6
000000002000 - 09 - 26 - 0000 September 26 , 2000 118 -- 125 ( 103 -- 110 edited ) Androids 7 000000002003 - 02 - 11 - 0000 February 11 , 2003 126 -- 139 ( 111
-- 124 edited ) Imperfect Cell 8 000000002003 - 03 - 04 - 0000 March 4 ,
</item 7>

<item 8>
List of Dragon Ball Z episodes
! Yabō wa Yurusanai '' ( 待っ てろ バビディ ! ! 野望 は 許さ ない ) June 22 , 1994 October 31 , 2001 231 216 `` The Seal is Broken ! Out Comes the Vicious Majin Boo ! ! '' /
`` Magic Ball of Buu '' `` Toketa Fūin ! Deruzo Kyōaku Majin Bū ! ! '' ( 解け た 封印 ! 出る ぞ 凶悪 魔 人 ブウ ! ! ) June 29 , 1994 November 1 , 2001 232 217 `` I Wo n't
Allow the Revival ! ! A Kamehame - Ha of Resistance '' / `` Buu is Hatched ! '' `` Fukkatsu Sasenai ! ! Teikō no Kamehameha '' ( 復活 させない ! !
</item 8>

<item 9>
List of Dragon Ball Z episodes
2007 6 75 -- 107 Frieza Saga Season Four February 19 , 2008 6 108 -- 139 Garlic Jr. / Trunks / Androids Saga Season Five May 27 , 2008 6 140 -- 165 Imperfect
Cell / Perfect Cell Saga Season Six September 16 , 2008 6 166 -- 194 Cell Games Saga Season Seven November 11 , 2008 6 195 -- 219 Great Saiyaman / World
Tournament Saga Season Eight February 10 , 2009 6 220 -- 253 Babidi / Majin Buu Saga Season Nine May 19 , 2009 6 254 -- 291 Fusion / Kid Buu Saga Funimation
Dragon Box Z Sets ( edit ) Name Date Discs Episodes Dragon Box Z , Vol. 1 November 17 , 2009 6 1 -- 42 Dragon Box Z , Vol. 2 February 16 , 2010 6 43 -- 84
Dragon Box Z , Vol. 3 May 4 , 2010 6 85 -- 126 Dragon Box Z , Vol.
</item 9>

<item 10>
List of Dragon Ball Z episodes
Season Episodes Japanese airdates English airdates Saiyan Saga 39 ( 1 -- 39 ) April 26 , 1989 -- March 7 , 1990 September 13 , 1996 -- September 20 , 1997 (
edited ) June 14 , 2005 -- August 18 , 2005 ( uncut ) Namek and Captain Ginyu Sagas 35 ( 40 -- 74 ) March 14 , 1990 -- January 16 , 1991 September 20 , 1997 --
April 4 , 1998 ( edited ) September 13 , 1999 -- September 20 , 1999 ( uncut ep. 68 -- 74 ) August 22 , 2005 -- October 10 , 2005 ( uncut ep. 40 -- 67 ) Frieza
Saga 33 ( 75 -- 107 ) January 23 , 1991 -- September 11 , 1991 September 21 , 1999 -- November 3 , 1999 Garlic Jr. , Trunks and Androids Sagas 32 ( 108 -- 139 )
September 18 ,
</item 10>
=== END ITEM id=eedff9d33a81a85f ===
