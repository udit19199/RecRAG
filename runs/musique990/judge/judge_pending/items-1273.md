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

=== ITEM id=6362a4052ff03028 ===
Gold sentences and facts:
Sentence 0: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 0.0: Quinn was born in Green Bay, Wisconsin.
  Fact 0.1: Quinn was a realtor.
  Fact 0.2: Quinn served on the Green Bay Common Council from 1955 until 1973.
  Fact 0.3: Quinn served on the Brown County, Wisconsin Board of Supervisors from 1955 until 1973.
  Fact 0.4: Quinn served on the local Board of Education from 1955 until 1973.
  Fact 0.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 0.6: Quinn was a Republican.
Sentence 1: Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of Historic Places in 1974.
  Fact 1.0: Main Hall is an academic building.
  Fact 1.1: Main Hall is on the campus of Lawrence University.
  Fact 1.2: Lawrence University is in Appleton, Wisconsin.
  Fact 1.3: Main Hall was constructed in 1853.
  Fact 1.4: Main Hall was listed on the National Register of Historic Places in 1974.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school.
  Fact 2.1: Pulaski High School is in Pulaski, Wisconsin.
  Fact 2.2: Pulaski High School is in Brown County, Wisconsin.
  Fact 2.3: Pulaski High School's school district also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.4: Pulaski High School serves students in grades 9 through 12.
  Fact 2.5: Pulaski High School's mascot is the Red Raider.
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born on November 2, 1842.
  Fact 3.1: John C. Petersen died on July 10, 1887.
  Fact 3.2: John C. Petersen was an American butcher.
  Fact 3.3: John C. Petersen was an American farmer.
  Fact 3.4: John C. Petersen was from Appleton, Wisconsin.
  Fact 3.5: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.6: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.7: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 3.8: John C. Petersen was opposed by a Democrat in the re-election.

Retrieved items:
<item 1>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 1>

<item 2>
Main Hall (Lawrence University)
Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of
Historic Places in 1974.
</item 2>

<item 3>
Dallas Municipal Building
The Dallas Municipal Building is a Dallas Landmark located along S. Harwood Street between Main and Commerce Street in the Main Street District of downtown
Dallas, Texas that served as the city's fourth City Hall. The structure is also a Recorded Texas Historic Landmark and a contributing property in the Harwood
Street Historic District, located across the street from Main Street Garden Park.
</item 3>

<item 4>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 4>

<item 5>
Grand Army of the Republic Hall (Johnstown, Pennsylvania)
Grand Army of the Republic Hall is a historic clubhouse building located at Johnstown, Cambria County, Pennsylvania. It was built in 1893, and is a three-story
brick building with a flat roof, three bays by seven bays. The front facade features two carved stone insets with a cannon and crossed sword motif. It was built
by the local chapter of the Grand Army of the Republic and later converted to offices. The building was damaged in the Flood of 1977.
</item 5>

<item 6>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 6>

<item 7>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 7>

<item 8>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 8>

<item 9>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 9>

<item 10>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 10>

<item 11>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 11>

<item 12>
Hampton Double Square Historic District
The Hampton Double Square Historic District is a historic district located in Hampton, Iowa, United States. It has been listed on the National Register of
Historic Places since 2003. At the time of its nomination it contained 43 resources, which included 28 contributing buildings, two contributing sites, 10
non-contributing buildings, one non-contributing site, one non-contributing structures, and on non-contributing object. The town of Hampton was laid out by H.P.
Allen, who was the county surveyor, in June 1856. The original plat was eight blocks by eight blocks in the shape of an “L”. Near the center of the “L” was the
two-block, or double, square. While many county seats in Iowa have a courthouse square, the double square is a rarity. Four double squares were platted in Iowa,
but only those in Hampton and Sidney survived their early period of development. Estherville's square was platted as a four-block square, but its development
created a double square instead. Hampton has the only symmetrical double square plan in the state. The double square exemplifies the two primary functions of a
public square, both commercial and public development.
</item 12>

<item 13>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 13>

<item 14>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 14>

<item 15>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 15>

<item 16>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 16>

<item 17>
Landover, Maryland
Landover is an unincorporated community and census-designated place in Prince George's County, Maryland, United States. Landover is located within very close
proximity to Washington D.C. although it does not directly border Washington D.C. unlike its neighboring communities, Chapel Oaks and Fairmount Heights, which
directly border Washington D.C. and go all the way up to/ touch the Maryland/ D.C. line. As of the 2010 census it had a population of 23,078.
</item 17>

<item 18>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 18>

<item 19>
The Hague City Hall
The Hague City Hall is the city hall of The Hague, Netherlands. It was designed in 1986 by American architect Richard Meier and completed in 1995. It is located
in the new city centre, and incorporates the council chamber, the main public library, as well as cafés, exhibition spaces, and a wedding room. At its centre is
a large atrium, flanked by two large slab buildings 10- and 12-storey tall. The library is located at the northwestern end of the building complex in a
semicircular building.
</item 19>

<item 20>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 20>
=== END ITEM id=6362a4052ff03028 ===

=== ITEM id=bc1935ee1a1142ff ===
Gold sentences and facts:
Sentence 0: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 0.0: Sebastian Cabot (1474 – December 1557) was an Italian explorer.
  Fact 0.1: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 0.2: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 0.3: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.
Sentence 1: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 1.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 1.1: Paula Santiago is a Mexican mixed media artist.
  Fact 1.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 1.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 1.4: Most of Paula Santiago's work is made with her own blood and hair.
Sentence 2: Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite (2002).
  Fact 2.0: Manuel Balbi was born on March 13, 1978, in Guadalajara, Jalisco, Mexico.
  Fact 2.1: Manuel Balbi is a Mexican actor.
  Fact 2.2: Manuel Balbi is known for Seres: Genesis (2010).
  Fact 2.3: Manuel Balbi is known for Casi treinta (2014).
  Fact 2.4: Manuel Balbi is known for Agua y aceite (2002).
Sentence 3: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 3.0: John Cabot (Italian: Giovanni Caboto) lived from c. 1450 to c. 1500.
  Fact 3.1: John Cabot was a Venetian navigator and explorer.
  Fact 3.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 3.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 3.4: The Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site, to mark the 500th anniversary of Cabot's expedition.
  Fact 3.5: Alternative locations for Cabot's first landing site have also been proposed.

Retrieved items:
<item 1>
Manuel Balbi
Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite
(2002).
</item 1>

<item 2>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 2>

<item 3>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 3>

<item 4>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 4>

<item 5>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 5>

<item 6>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 6>

<item 7>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 7>

<item 8>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 8>

<item 9>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 9>

<item 10>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 10>
=== END ITEM id=bc1935ee1a1142ff ===

=== ITEM id=010dfc63bbdcd3a5 ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 1.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 1.1: A Japanese fishing village was located near the Long Wharf.
  Fact 1.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 1.3: White Americans were often well-disposed towards the Japanese.
  Fact 1.4: White Americans were often condescending towards the Chinese.
  Fact 1.5: The Japanese and Chinese were often viewed differently by White Americans.
  Fact 1.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 2: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 2.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 2.1: Sony Music is managed and operated by Sony Corporation of America (SCA).
  Fact 2.2: SCA is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 2.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 2.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 2.5: In 1966, the company was reorganized to become CBS Records.
  Fact 2.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 2.7: In 1991, Sony renamed the company SME.
  Fact 2.8: SME is the world's second largest recorded music company, after Universal Music Group.
Sentence 3: Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
  Fact 3.0: Långa nätter is the debut album by singer-songwriter Melissa Horn.
  Fact 3.1: Långa nätter was released on April 30, 2008.
  Fact 3.2: Långa nätter was released on Sony Music Entertainment.
  Fact 3.3: Långa nätter was produced by Lasse Englund and Jan Radesjö.
  Fact 3.4: The album Långa nätter features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut".
  Fact 3.5: "Som jag hade dig förut" is a duet with Lars Winnerbäck.

Retrieved items:
<item 1>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 1>

<item 2>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 2>

<item 3>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 3>

<item 4>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 4>

<item 5>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 5>

<item 6>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 6>

<item 7>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 7>

<item 8>
Switzerland
In the 2000s, domestic and international institutions expressed concern about what they perceived as an increase in xenophobia, particularly in some political
campaigns. In reply to one critical report the Federal Council noted that "racism unfortunately is present in Switzerland", but stated that the high proportion
of foreign citizens in the country, as well as the generally unproblematic integration of foreigners", underlined Switzerland's openness.
</item 8>

<item 9>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 9>

<item 10>
Somalis
While the distribution of Somalis per country in Europe is hard to measure because the Somali community on the continent has grown so quickly in recent years,
an official 2010 estimate reported 108,000 Somalis living in the United Kingdom. Somalis in Britain are largely concentrated in the cities of London, Sheffield,
Bristol, Birmingham, Cardiff, Liverpool, Manchester, Leeds, and Leicester, with London alone accounting for roughly 78% of Britain's Somali population. There
are also significant Somali communities in Sweden: 57,906 (2014); the Netherlands: 37,432 (2014); Norway: 38,413 (2015); Denmark: 18,645 (2014); and Finland:
16,721 (2014).
</item 10>
=== END ITEM id=010dfc63bbdcd3a5 ===

=== ITEM id=f56ce7181a85e1a7 ===
Gold sentences and facts:
Sentence 0: Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
  Fact 0.0: Another common measurement of personal income is the mean household income.
  Fact 0.1: Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households.
  Fact 0.2: For mean income, the income of all households is divided by the number of all households.
  Fact 0.3: The mean income is usually more affected by the relatively unequal distribution of income, which tilts towards the top.
  Fact 0.4: As a result, the mean tends to be higher than the median income.
  Fact 0.5: The top earning households boost the mean income.
  Fact 0.6: According to the US Census Bureau 2014 Annual Social and Economic Supplement, the mean household income in the United States was $72,641.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch stars Priscilla Barnes.
  Fact 1.3: The Wild Women of Chastity Gulch stars Lee Horsley.
  Fact 1.4: The Wild Women of Chastity Gulch stars Joan Collins.
  Fact 1.5: The Wild Women of Chastity Gulch stars Donny Osmond.
  Fact 1.6: The Wild Women of Chastity Gulch stars Morgan Brittany.
  Fact 1.7: The Wild Women of Chastity Gulch stars Lisa Whelchel.
  Fact 1.8: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.9: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.10: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968-1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972-1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997-1999).

Retrieved items:
<item 1>
Valley girl
Valley girl is a socio - economic stereotype depicting a class of women characterized by the colloquial California English dialect Valleyspeak and materialism.
</item 1>

<item 2>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 2>

<item 3>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 3>

<item 4>
The Naked Wine Show
Sterling has blogged for and hosted "The Naked Wine Show" since 2008 and has written for the show in Canada's "National Post" newspaper about her travels to
wine destinations like France's Blois and Chaumont.
</item 4>

<item 5>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 5>

<item 6>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 6>

<item 7>
Wild Women
Wild Women is a 1918 American comedy western film directed by John Ford and featuring Harry Carey. The film is considered to be lost.
</item 7>

<item 8>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 8>

<item 9>
The Goddess of Sagebrush Gulch
The Goddess of Sagebrush Gulch is a 1912 American short silent Western film directed by D. W. Griffith and starring Blanche Sweet.
</item 9>

<item 10>
Economic inequality
In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On
average, women are more likely than men to consider factors other than pay when looking for work, and may be less willing to travel or relocate. Thomas Sowell,
in his book Knowledge and Decisions, claims that this difference is due to women not taking jobs due to marriage or pregnancy, but income studies show that that
does not explain the entire difference. A U.S. Census's report stated that in US once other factors are accounted for there is still a difference in earnings
between women and men. The income gap in other countries ranges from 53% in Botswana to -40% in Bahrain.
</item 10>
=== END ITEM id=f56ce7181a85e1a7 ===
