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

=== ITEM id=4b87e846c4149754 ===
Gold sentences and facts:
Sentence 0: In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
  Fact 0.0: In 1988, Dottie Hinson (played by Geena Davis) attends the opening of the new All-American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of Fame.
  Fact 0.1: Dottie Hinson sees many of her former teammates and friends at the exhibit.
  Fact 0.2: Dottie Hinson's sighting of her former teammates and friends prompts a flashback to 1943.
Sentence 1: Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was launched by the film.
  Fact 1.0: Thelma & Louise is a 1991 American road film.
  Fact 1.1: Thelma & Louise was produced by Ridley Scott and Mimi Polk Gitlin.
  Fact 1.2: Thelma & Louise was directed by Ridley Scott.
  Fact 1.3: Thelma & Louise was written by Callie Khouri.
  Fact 1.4: Geena Davis stars as Thelma in Thelma & Louise.
  Fact 1.5: Susan Sarandon stars as Louise in Thelma & Louise.
  Fact 1.6: Thelma and Louise are two friends who embark on a road trip with unforeseen consequences.
  Fact 1.7: The supporting cast of Thelma & Louise includes Harvey Keitel, Michael Madsen, and Brad Pitt.
  Fact 1.8: Brad Pitt's career was launched by Thelma & Louise.

Retrieved items:
<item 1>
Thelma & Louise
Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise,
two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was
launched by the film.
</item 1>

<item 2>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 2>

<item 3>
Thelma & Louise
Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis
as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael
Madsen, and Brad Pitt, whose career was launched by the film.
</item 3>

<item 4>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 4>

<item 5>
Female buddy film
A female buddy film is a type of buddy film in which the main characters are females, and the film's events center on their situations. The cast may is often
mainly female, depending on the plot. "The female buddy film is a recent trend in mainstream cinema. "Thelma & Louise" with its darker themes, remains one of
the most notable female buddy films to date and had a similar popular impact as "Butch Cassidy and the Sundance Kid" in the early 1990s. Similar films also
paved the way for onscreen female friendships such as that between Evelyn Couch and Ninny Threadgoode in "Fried Green Tomatoes". Other popular duos include
those in "Waiting to Exhale" and "Walking and Talking"."
</item 5>

<item 6>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 6>

<item 7>
Thelma Hopkins (athlete)
Thelma Elizabeth Hopkins (born 16 March 1936 in Kingston upon Hull) is a Northern Irish athlete, who competed in the high and the long jump.
</item 7>

<item 8>
Tsilla Chelton
Tsilla Chelton (21 June 1919 – 15 July 2012) was a French actress of theatre and film, famous for playing the main role in 1990 film Tatie Danielle, in which
she was nominated for a Cesar award and as an elderly Dominican in Soeur Sourire.
</item 8>

<item 9>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 9>

<item 10>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 10>
=== END ITEM id=4b87e846c4149754 ===

=== ITEM id=8788910e2a84e6de ===
Gold sentences and facts:
Sentence 0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 0.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 0.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 0.2: Pulaski High School serves students in grades 9 through 12.
  Fact 0.3: The mascot of Pulaski High School is the Red Raider.
Sentence 1: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 1.0: Quinn was born in Green Bay, Wisconsin.
  Fact 1.1: Quinn was a realtor.
  Fact 1.2: Quinn served on the Green Bay Common Council.
  Fact 1.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 1.4: Quinn served on the local Board of Education.
  Fact 1.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 1.6: Quinn was a Republican.
Sentence 2: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 2.0: John C. Petersen (November 2, 1842 - July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin.
  Fact 2.1: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 2.2: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 2.3: John C. Petersen was re-elected the next year as a Greenback Democrat.
  Fact 2.4: John C. Petersen was opposed by a Democrat in the re-election.
Sentence 3: Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
  Fact 3.0: Tenement is a three-piece rock band from Appleton, Wisconsin.
  Fact 3.1: Tenement was formed in 2006.
  Fact 3.2: Tenement is often associated with the American hardcore punk scene.
  Fact 3.3: Tenement's recorded output has been described as everything from noise pop to fuzz punk.
  Fact 3.4: In a live setting, Tenement is often known for experimentation, improvisation, and high-energy performance.
  Fact 3.5: The visual art of singer/guitarist Amos Pitsch is associated with most of Tenement's records.
  Fact 3.6: The visual art of Amos Pitsch is associated with several records by other notable punk and hardcore bands.
  Fact 3.7: In 2016, Tenement was included in Rolling Stone's '10 Great Modern Punk Bands'.

Retrieved items:
<item 1>
Menomonie (town), Wisconsin
Menomonie is a town in Dunn County, Wisconsin, United States. The population was 3,174 at the 2000 census. The unincorporated communities of Cedar Falls and
Irvington lie within the town, as does most of the City of Menomonie.
</item 1>

<item 2>
Nekoosa, Wisconsin
Nekoosa is a city in Wood County, Wisconsin, United States. Its name derives from the Ho-Chunk word, "Nįįkuusra", "Nakrusa", or "Nįkusara" which translates to
"running water." The population was 2,580 at the 2010 census.
</item 2>

<item 3>
2018 Wisconsin gubernatorial election
The 2018 Wisconsin gubernatorial election will take place on November 6, 2018, to determine the governor and lieutenant governor of the U.S. state of Wisconsin.
It will occur concurrently with the election of Wisconsin's Class I U.S. Senate seat, as well as other elections to the United States Senate in other states and
elections to the United States House of Representatives and various state and local elections.
</item 3>

<item 4>
Wausaukee (town), Wisconsin
Wausaukee is a town in Marinette County, Wisconsin, United States. The estimated population was 573 in 2011. The Village of Wausaukee is located within the
town. The unincorporated community of Cedarville is located partially in the town.
</item 4>

<item 5>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 5>

<item 6>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 6>

<item 7>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 7>

<item 8>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 8>

<item 9>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 9>

<item 10>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 10>
=== END ITEM id=8788910e2a84e6de ===

=== ITEM id=7edc36b483ed6e17 ===
Gold sentences and facts:
Sentence 0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 0.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 0.1: Samuel Brannan confirmed the rumors of the discovery of gold.
  Fact 0.2: Samuel Brannan was a San Francisco newspaper publisher and merchant.
Sentence 1: On the morning of 11 September 2001, 19 men affiliated with al-Qaeda hijacked four airliners all bound for California. Once the hijackers assumed control of the airliners, they told the passengers that they had the bomb on board and would spare the lives of passengers and crew once their demands were met – no passenger and crew actually suspected that they would use the airliners as suicide weapons since it had never happened before in history. The hijackers – members of al-Qaeda's Hamburg cell – intentionally crashed two airliners into the Twin Towers of the World Trade Center in New York City. Both buildings collapsed within two hours from fire damage related to the crashes, destroying nearby buildings and damaging others. The hijackers crashed a third airliner into the Pentagon in Arlington County, Virginia, just outside Washington D.C. The fourth plane crashed into a field near Shanksville, Pennsylvania, after some of its passengers and flight crew attempted to retake control of the plane, which the hijackers had redirected toward Washington D.C., to target the White House, or the U.S. Capitol. No flights had survivors. A total of 2,977 victims and the 19 hijackers perished in the attacks.
  Fact 1.0: Samuel Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.1: Samuel Brannan walked through the streets of San Francisco.
  Fact 1.2: Samuel Brannan held aloft a vial of gold while walking through the streets of San Francisco.
  Fact 1.3: Samuel Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: The history of Sacramento, California began around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
  Fact 2.4: John Sutter, Sr. constructed the embarcadero a few years before 1848.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 1>

<item 2>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 2>

<item 3>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 3>

<item 4>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 4>

<item 5>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 5>

<item 6>
War on Terror
On the morning of 11 September 2001, 19 men affiliated with al-Qaeda hijacked four airliners all bound for California. Once the hijackers assumed control of the
airliners, they told the passengers that they had the bomb on board and would spare the lives of passengers and crew once their demands were met – no passenger
and crew actually suspected that they would use the airliners as suicide weapons since it had never happened before in history. The hijackers – members of
al-Qaeda's Hamburg cell – intentionally crashed two airliners into the Twin Towers of the World Trade Center in New York City. Both buildings collapsed within
two hours from fire damage related to the crashes, destroying nearby buildings and damaging others. The hijackers crashed a third airliner into the Pentagon in
Arlington County, Virginia, just outside Washington D.C. The fourth plane crashed into a field near Shanksville, Pennsylvania, after some of its passengers and
flight crew attempted to retake control of the plane, which the hijackers had redirected toward Washington D.C., to target the White House, or the U.S. Capitol.
No flights had survivors. A total of 2,977 victims and the 19 hijackers perished in the attacks.
</item 6>

<item 7>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 7>

<item 8>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 8>

<item 9>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 9>

<item 10>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 10>
=== END ITEM id=7edc36b483ed6e17 ===

=== ITEM id=a6393a47cac7a99f ===
Gold sentences and facts:
Sentence 0: Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy) Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3 ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1 (CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official website
  Fact 0.0: Venice's official name in Italian is Comune di Venezia.
  Fact 0.1: The collage of Venice shows Piazza San Marco at the top left.
  Fact 0.2: The collage shows a view of the city after Piazza San Marco.
  Fact 0.3: The collage shows the Grand Canal.
  Fact 0.4: The collage shows the interior of La Fenice.
  Fact 0.5: The collage shows the Island of San Giorgio Maggiore.
  Fact 0.6: Venice is located in the region of Veneto.
  Fact 0.7: Venice is in the metropolitan city of Venice (VE).
  Fact 0.8: Venice's frazioni include Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca, Lido and Zelarino.
  Fact 0.9: Venice's mayor is Luigi Brugnaro, who is independent.
  Fact 0.10: Venice's total area is 414.57 km (160.07 sq mi).
  Fact 0.11: Venice's elevation is 1 m (3 ft).
  Fact 0.12: Venice's population in 2018 was 260,897.
  Fact 0.13: Venice's density is 630 per km (1,600 per sq mi).
  Fact 0.14: The Italian demonym for Venice is Veneziano, plural Veneziani.
  Fact 0.15: The English demonym for Venice is Venetian, plural Venetians.
  Fact 0.16: Venice is in the UTC+1 (CET) time zone.
  Fact 0.17: Venice observes summer daylight saving time of UTC+2 (CEST).
  Fact 0.18: Venice's postal code is 30100.
  Fact 0.19: Venice's dialing code is 041.
  Fact 0.20: Venice's ISTAT code is 027042.
  Fact 0.21: Venice's patron saint is St. Mark the Evangelist.
  Fact 0.22: Venice's saint day is 25 April.
  Fact 0.23: Venice has an official website.
Sentence 1: Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage Site.
  Fact 1.0: Venice is a city in northeastern Italy.
  Fact 1.1: Venice is the capital of the Veneto region.
  Fact 1.2: Venice's Italian name is Venezia.
  Fact 1.3: Venice's Venetian names are Venesia and Venexia.
  Fact 1.4: Venice is situated across a group of 118 small islands.
  Fact 1.5: The islands of Venice are separated by canals.
  Fact 1.6: The islands of Venice are linked by 400 bridges.
  Fact 1.7: The islands are located in the shallow Venetian Lagoon.
  Fact 1.8: The Venetian Lagoon is an enclosed bay.
  Fact 1.9: The Venetian Lagoon lies between the mouths of the Po and the Piave rivers.
  Fact 1.10: More exactly, the Venetian Lagoon lies between the Brenta and the Sile.
  Fact 1.11: Parts of Venice are renowned for the beauty of their settings.
  Fact 1.12: Parts of Venice are renowned for their architecture.
  Fact 1.13: Parts of Venice are renowned for their artwork.
  Fact 1.14: The Venetian lagoon is listed as a UNESCO World Heritage Site.
  Fact 1.15: A part of the city of Venice is listed as a UNESCO World Heritage Site.

Retrieved items:
<item 1>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 1>

<item 2>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 2>

<item 3>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 3>

<item 4>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 4>

<item 5>
Sea of Sardinia
The Sea of Sardinia is a body of water in the Mediterranean Sea between the Spanish archipelago of Balearic Islands and the Italian island of Sardinia.
</item 5>

<item 6>
Naples, Florida
Naples is a city in Collier County, Florida, United States. As of 2015, the city's population was about 20,600. Naples is a principal city of the Naples - Marco
Island, Florida Metropolitan Statistical Area, which had a population of about 322,000 as of 2015. Naples is one of the wealthiest cities in the United States,
with the sixth highest per capita income in the country, and the second highest proportion of millionaires per capita in the US. Real estate is among the most
expensive in the country, with houses for sale in excess of $40 million.
</item 6>

<item 7>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 7>

<item 8>
Locate Triulzi railway station
Locate Triulzi railway station is a railway station in Italy. Located on the Milan–Genoa railway, it serves the municipality of Locate di Triulzi.
</item 8>

<item 9>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 9>

<item 10>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 10>

<item 11>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 11>

<item 12>
Venice
Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of
the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the
shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of
Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage
Site.
</item 12>

<item 13>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 13>

<item 14>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 14>

<item 15>
Fortore
The river rises from the slopes of Monte Altieri, which reaches above sea level. The Fortore, on the Adriatic side of the Apennines, collects the waters of four
small streams about from San Bartolomeo in Galdo. From there it runs in a northerly direction through a narrow and twisting valley between Daunian Mountains.
After , near Castelvetere in Val Fortore, it exits from the province of Benevento. In its lower course it forms the border between the provinces of Campobasso
and Foggia. The Fortore flows into the Adriatic Sea not far from Lake Lesina.
</item 15>

<item 16>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 16>

<item 17>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 17>

<item 18>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 18>

<item 19>
Strasbourg
With a population of 768,868 in 2012, Strasbourg's metropolitan area (only the part of the metropolitan area on French territory) is the ninth largest in France
and home to 13% of the ACAL region's inhabitants. The transnational Eurodistrict Strasbourg-Ortenau had a population of 915,000 inhabitants in 2014.
</item 19>

<item 20>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 20>
=== END ITEM id=a6393a47cac7a99f ===

=== ITEM id=409e5110bb6c3bac ===
Gold sentences and facts:
Sentence 0: "Unbreakable" is the debut single by English musician James Cottriall, from his first studio album "Sincerely Me". It was released in Austria as a digital download on 9 April 2010, it received massive support from almost every local and national Austrian radio station. The song was written by James Cottriall and produced by Alexander Kahr. It entered the Austrian Singles Chart at number 47 and peaked to number 16, It reached number 1 in the Ö3 Hörercharts (Most Requested Charts for Austria) and remained in the Top 40 Charts for 20 weeks. The song was also featured on the Ö3 Greatest Hits vol. 50 and AustroPop Forever Vol. 4 compilation albums.
  Fact 0.0: "Unbreakable" is the debut single by English musician James Cottriall.
  Fact 0.1: "Unbreakable" is from James Cottriall's first studio album "Sincerely Me".
  Fact 0.2: "Unbreakable" was released in Austria as a digital download on 9 April 2010.
  Fact 0.3: "Unbreakable" received massive support from almost every local and national Austrian radio station.
  Fact 0.4: "Unbreakable" was written by James Cottriall.
  Fact 0.5: "Unbreakable" was produced by Alexander Kahr.
  Fact 0.6: "Unbreakable" entered the Austrian Singles Chart at number 47.
  Fact 0.7: "Unbreakable" peaked at number 16.
  Fact 0.8: "Unbreakable" reached number 1 in the Ö3 Hörercharts (Most Requested Charts for Austria).
  Fact 0.9: "Unbreakable" remained in the Top 40 Charts for 20 weeks.
  Fact 0.10: "Unbreakable" was featured on the Ö3 Greatest Hits vol. 50 compilation album.
  Fact 0.11: "Unbreakable" was featured on the AustroPop Forever Vol. 4 compilation album.
Sentence 1: James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
  Fact 1.0: James Cottriall was born on 1 January 1986 in Stratford upon Avon.
  Fact 1.1: James Cottriall is an English musician.
  Fact 1.2: James Cottriall currently lives in Los Angeles, California.
  Fact 1.3: James Cottriall became famous throughout Austria with the success of his first single, "Unbreakable".
  Fact 1.4: "Unbreakable" spent twenty weeks in the Austrian top 40 charts in summer 2010.
  Fact 1.5: "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.

Retrieved items:
<item 1>
I Will Not Bow
"I Will Not Bow" is the first single by American rock band Breaking Benjamin's 2009 album "Dear Agony". It was featured in the ending credits of the Bruce
Willis film "Surrogates". The song was not written specifically for the film, but according to drummer Chad Szeliga, "Ben sent a few songs to our record label,
Hollywood Records," which is owned by Disney, who then decided they "wanted a Breaking Benjamin song for this movie." The song was also being used heavily on
MLB Network as lead-in and lead-out music during the 2010 MLB postseason.
</item 1>

<item 2>
Unbreakable (film)
Unbreakable was released in the United States on November 22, 2000, in 2,708 theaters and grossed $30.3 million in its opening weekend, finishing second at the
box office. The film ended up earning $95 million domestically and $153.1 million internationally for a total of $248.1 million, against its $75 million
production budget.
</item 2>

<item 3>
Unbreakable (James Cottriall song)
"Unbreakable" is the debut single by English musician James Cottriall, from his first studio album "Sincerely Me". It was released in Austria as a digital
download on 9 April 2010, it received massive support from almost every local and national Austrian radio station. The song was written by James Cottriall and
produced by Alexander Kahr. It entered the Austrian Singles Chart at number 47 and peaked to number 16, It reached number 1 in the Ö3 Hörercharts (Most
Requested Charts for Austria) and remained in the Top 40 Charts for 20 weeks. The song was also featured on the Ö3 Greatest Hits vol. 50 and AustroPop Forever
Vol. 4 compilation albums.
</item 3>

<item 4>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 4>

<item 5>
Josh LaBove
Joshua Labove (born March 22, 1986 in Manhasset, New York) has often been credited in TV and film performances as a child actor in the late 1980s and 1990s.
</item 5>

<item 6>
Unbreakable Kimmy Schmidt
Unbreakable Kimmy Schmidt is an American web television sitcom created by Tina Fey and Robert Carlock, starring Ellie Kemper in the title role, that has
streamed on Netflix since March 6, 2015. Originally set for a 13 - episode first season on NBC for spring 2015, the show was sold to Netflix and given a two -
season order.
</item 6>

<item 7>
Mike and Dave Need Wedding Dates
Principal photography began on May 25, 2015, and lasted through August 13, 2015. On June 2, the main cast began filming in Oahu, Hawaii. On June 3, Efron was
spotted filming. On June 11, Kendrick was spotted filming. On June 12, Efron and DeVine were filming on a Hawaiian beach. On June 15, Efron was on set with
DeVine. On June 16, more filming occurred involving the film's main characters.
</item 7>

<item 8>
Edward Furlong
Edward Walter Furlong (born August 2, 1977) is an American actor and musician. Furlong won Saturn and MTV Movie Awards for his breakthrough performance as John
Connor in Terminator 2: Judgment Day (1991). The following year he gave an Independent Spirit Award - nominated turn opposite Jeff Bridges in American Heart,
and earned a second Saturn Award nomination for his work in Pet Sematary Two. He won a Young Artist Award for his performance alongside Kathy Bates in A Home of
Our Own (1993), and shared a further ensemble nomination with the cast of the film.
</item 8>

<item 9>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 9>

<item 10>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 10>
=== END ITEM id=409e5110bb6c3bac ===
