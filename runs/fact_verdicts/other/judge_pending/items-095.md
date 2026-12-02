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

=== ITEM id=76a40db211a7c958 ===
Gold sentences and facts:
Sentence 0: 1924 Winter Olympics medal table Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR ) 7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49
  Fact 0.0: The 1924 Winter Olympics medal table has the columns Rank, NOC, Gold, Silver, Bronze, and Total.
  Fact 0.1: The medal table lists Norway (NOR) with the values 7, 6, and 17.
  Fact 0.2: The medal table lists Finland (FIN) with the value 11.
  Fact 0.3: The medal table lists Austria (AUT) with the value 0.
  Fact 0.4: The medal table lists Switzerland (SUI) with the value 0.
  Fact 0.5: The medal table lists United States (USA) with the value 6.
  Fact 0.6: The medal table lists Great Britain (GBR) with the value 7.
  Fact 0.7: The medal table lists Sweden (SWE) with the values 0 and 8.
  Fact 0.8: The medal table lists Canada (CAN) with the values 0, 0, and 9.
  Fact 0.9: The medal table lists France (FRA), marked with an asterisk, with the values 0, 0, and 10.
  Fact 0.10: The medal table lists Belgium (BEL) with the values 0 and 0.
  Fact 0.11: The medal table's total row for the 10 NOCs lists the values 16, 16, 17, and 49.
Sentence 1: The 1924 Winter Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics until 2014 .
  Fact 1.0: The 1924 Winter Olympics was officially known as the I Olympic Winter Games.
  Fact 1.1: At the time, the 1924 Winter Olympics was known as Semaine Internationale des Sports d'Hiver ("International Winter Sports Week").
  Fact 1.2: The 1924 Winter Olympics was a winter multi-sport event.
  Fact 1.3: The 1924 Winter Olympics was held in Chamonix, France.
  Fact 1.4: The 1924 Winter Olympics was held from 25 January to 5 February 1924.
  Fact 1.5: Norway topped the medal table of the 1924 Winter Olympics.
  Fact 1.6: Norway collected seventeen medals in total at the 1924 Winter Olympics.
  Fact 1.7: Norway collected four gold medals at the 1924 Winter Olympics.
  Fact 1.8: Three of Norway's four gold medals at the 1924 Winter Olympics were won by Thorleif Haug.
  Fact 1.9: Thorleif Haug won his gold medals in the nordic combined and cross-country skiing events.
  Fact 1.10: Norway achieved two podium sweeps at the 1924 Winter Olympics.
  Fact 1.11: Norway won all three medals in the 50 km cross-country skiing event at the 1924 Winter Olympics.
  Fact 1.12: Norway won all three medals in the nordic combined event at the 1924 Winter Olympics.
  Fact 1.13: Norway's two podium sweeps at the 1924 Winter Olympics remained a record at the Winter Olympics until 2014.

Retrieved items:
<item 1>
1924 Winter Olympics medal table
Partly due to this , varying figures are reported for the number of participants . The International Olympic Committee ( IOC ) website suggests that 258
athletes from 16 nations participated in 16 events across 9 sports . In contrast , the Sports - Reference website lists 313 participants from 19 countries .
Bill Mallon , a prominent Olympic Games historian , quotes a figure of 291 competitors in his Historical Dictionary of the Olympic Movement . Meanwhile the
official report for the 1924 Summer and Winter Olympics listed 293 athletes from 17 nations . Finland placed second on the table , collecting four gold medals
amongst a total of eleven . Clas Thunberg won five of their medals , achieving a medal in each of the speed skating events he took part in ; collecting three
gold medals , one silver and one bronze . Eight of the competing nations achieved at least one gold medal , with only Belgium and the hosts , France , medalling
without winning a gold medal . One medal was reallocated in 1974 ; during the games , Thorleif Haug of Norway had been awarded the bronze medal in ski jumping ,
along with his three gold medals .
</item 1>

<item 2>
1924 Winter Olympics medal table
A Norwegian historian discovered that there had been a scoring error , and an American , Anders Haugen , had actually finished in third place . As Haug had died
in 1934 , his daughter presented Haugen , aged 83 , with his medal . In the official report , the classification of nations is ranked not by medals , but rather
by `` points '' , which were awarded for each position from first to sixth ; not exclusively for gold , silver and bronze . Due to this , Czechoslovakia were
included in the table ahead of Belgium , due to two fourth - place finishes , one fifth and one sixth . Italy were also present , in twelfth , for their
solitary sixth place . Contents ( hide ) 1 Medal table 2 See also 3 Notes 4 References Medal table ( edit ) Clas Thunberg won five speed skating medals at the
games for Finland . The medal table is based on information provided by the IOC and is consistent with IOC convention in its published medal tables . By default
, the table is ordered by the number of gold medals the athletes from a nation have won ( in this context , a nation is an entity represented by a National
Olympic Committee ) .
</item 2>

<item 3>
1924 Winter Olympics medal table
Sports Reference . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up ^ Mallon , Bill ; Heijmans , Jereon ( 2011 ) . Historical
Dictionary of the Olympic Movement . Plymouth , UK : Scarecrow Press . p. 46 . ISBN 978 - 0 - 8108 - 7522 - 7 . Archived from the original on 14 October 2017 .
Jump up ^ `` Official Report of the 1924 Olympic Games ( PDF ) ( in French ) . International Olympic Committee . 1924 . p. 662 . Archived ( PDF ) from the
original on 26 February 2016 . Jump up ^ Jorsett , Per ( 13 February 2009 ) . `` Thorleif Haug '' . Norsk biografisk leksikon ( in Norwegian ) . Oslo :
Kunnskapsforlaget . Archived from the original on 21 September 2017 . Retrieved 20 September 2017 .
</item 3>

<item 4>
1924 Winter Olympics medal table
International Olympic Committee . Archived from the original on 4 December 2008 . Retrieved 22 October 2017 . ( hide ) Olympic Games medal tables Olympic medal
All - time Olympic Games medal table Pierre de Coubertin medal Intercalated Games ( 1906 ) Summer Olympic Games 1896 1900 1904 1908 1912 1920 1924 1928 1932
1936 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1988 1992 2000 2008 2012 2016 Winter Olympic Games 1924 1928 1932 1936 1948 1952 1956 1960 1964 1968 1972
1976 1980 1984 1988 1992 1998 2002 2006 2014 2018 Lists of Olympic medalists List of stripped Olympic medals List of Olympic medals by host nation List of ties
for medals at the Olympics Retrieved from `` https://en.wikipedia.
</item 4>

<item 5>
1924 Winter Olympics medal table
wikipedia.org/w/index.php?title=1924_Winter_Olympics_medal_table&oldid=824811466 '' Categories : 1924 Winter Olympics Winter Olympics medal tables Hidden
categories : CS1 French - language sources ( fr ) CS1 Norwegian - language sources ( no ) Use dmy dates from October 2017 Use British English from October 2017
Featured lists Talk Contents About Wikipedia Беларуская Български Català Čeština Deutsch Español Esperanto فارسی Français 한국어 हिन्दी Magyar Македонски
Nederlands 日本 語 Polski Português Русский Slovenščina Suomi Svenska ไทย Türkçe Українська اردو 中文 17 more Edit links This page was last edited on 9 February 2018
, at 17 : 05 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to
the Terms of Use and Privacy Policy .
</item 5>

<item 6>
1924 Winter Olympics medal table
References ( edit ) ^ Jump up to : `` 1924 Medal Tally '' . Topend Sports . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . ^ Jump up
to : `` Chamonix 1924 '' . International Olympic Committee . Archived from the original on 1 September 2017 . Retrieved 24 August 2017 . Jump up ^ BMallon ( 18
February 2014 ) . `` Netherlands Speed Skating Medal Sweeps '' . OlympStats . Archived from the original on 25 August 2017 . Retrieved 25 August 2017 . Jump up
^ `` Bergsma breaks Olympic record to lead fourth Dutch medal sweep '' . Xinhuanet. 19 February 2014 . Archived from the original on 23 September 2015 .
Retrieved 25 August 2017 . ^ Jump up to : `` 1924 Chamonix Winter Games '' . Sports Reference . Archived from the original on 25 August 2017 .
</item 6>

<item 7>
1924 Winter Olympics medal table
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 7>

<item 8>
1924 Winter Olympics medal table
1924 Winter Olympics medal table - wikipedia 1924 Winter Olympics medal table Jump to : navigation , search Publicity poster for the event The 1924 Winter
Olympics , officially known as the I Olympic Winter Games , and known at the time as Semaine Internationale des Sports d'Hiver ( `` International Winter Sports
Week '' ) , was a winter multi-sport event held in Chamonix , France , from 25 January to 5 February 1924 . Norway topped the table , collecting seventeen
medals in total , including four gold , three of which were won by Thorleif Haug in the nordic combined and cross-country skiing events . Norway also achieved
two podium sweeps , winning all three medals in both the 50 km cross-country skiing and the nordic combined . This remained a record at the Winter Olympics
until 2014 . When it was held , the games were not formally recognised as being the Olympics , but acknowledged that they were held under the `` high patronage
of the International Olympic Committee '' . Partly due to this , varying figures are reported for the number of participants .
</item 8>

<item 9>
1924 Winter Olympics medal table
Two bronze medals were awarded in the 500 metres speed skating event for the third place tie . Key * Host nation ( France ) 1924 Winter Olympics medal table
Rank NOC Gold Silver Bronze Total Norway ( NOR ) 7 6 17 Finland ( FIN ) 11 Austria ( AUT ) 0 Switzerland ( SUI ) 0 United States ( USA ) 6 Great Britain ( GBR )
7 Sweden ( SWE ) 0 8 Canada ( CAN ) 0 0 9 France ( FRA ) * 0 0 10 Belgium ( BEL ) 0 0 Total ( 10 NOCs ) 16 16 17 49 See also ( edit ) List of 1924 Winter
Olympics medal winners Notes ( edit ) Jump up ^ No country achieved more than two podium sweeps until the Netherlands in 2014 , but the record was tied prior to
that ; by Norway themselves in 1928 and 1932 , the Soviet Union in 1964 , East Germany in 1972 and 1984 , and Germany in 1998 . References ( edit ) ^ Jump up to
: `` 1924 Medal Tally '' .
</item 9>

<item 10>
1924 Winter Olympics medal table
The number of silver medals is taken into consideration next and then the number of bronze medals . If nations are still tied , equal ranking is given and they
are listed alphabetically . Two bronze medals were awarded in the 500 metres speed skating event for the third place tie .
</item 10>
=== END ITEM id=76a40db211a7c958 ===

=== ITEM id=e9083cf9f33e8216 ===
Gold sentences and facts:
Sentence 0: Akademisches Kunstmuseum (English:Academic Art Museum) is an art museum in Bonn, Germany.
  Fact 0.0: Akademisches Kunstmuseum is also known in English as the Academic Art Museum.
  Fact 0.1: Akademisches Kunstmuseum is an art museum.
  Fact 0.2: Akademisches Kunstmuseum is located in Bonn, Germany.
Sentence 1: The Federal City of Bonn (] ) is a city on the banks of the Rhine in the German state of North Rhine-Westphalia, with a population of over 300,000.
  Fact 1.0: The Federal City of Bonn is a city.
  Fact 1.1: The Federal City of Bonn is on the banks of the Rhine.
  Fact 1.2: The Federal City of Bonn is in the German state of North Rhine-Westphalia.
  Fact 1.3: The Federal City of Bonn has a population of over 300,000.

Retrieved items:
<item 1>
Hans Aschenborn
Hans Anton Aschenborn (1 February 1888 – 10 April 1931) was a renowned animal painter of African wildlife.

 He worked both in Germany and in southern Africa.

 His work is featured in the older German Thieme-Becker or Saur art encyclopedia.

 A Master of Arts thesis by Karin Skawran concerning the graphic works of Hans Anton Aschenborn was published in the South African art and culture periodical,
"Lantern" in 1965.)

 In 1963 the University of Pretoria published a book about Aschenborn as an artist entitled, "Hans Anton Aschenborn : Mens en Kunstenaar".

 In 1970 another one followed by the Pretoria Art Museum (South Africa).

 Other publications on Aschenborn feature his etchings and linocuts.
</item 1>

<item 2>
Akademisches Kunstmuseum
Akademisches Kunstmuseum (English:Academic Art Museum) is an art museum in Bonn, Germany.

 It is the oldest museum in Bonn and houses the antique collection of the University of Bonn with more than 500 antique statues and reliefs, and over 2,000
originals.

 It is located in a neoclassical building at the southern end of the Hofgarten, near the Electoral Palace.
</item 2>

<item 3>
National Museum, Kraków
The National Museum in Kraków (Polish: "Muzeum Narodowe w Krakowie" ), popularly abbreviated as MNK, established in 1879, is the main branch of Poland's
National Museum, which has several independent branches with permanent collections around the country.

 The Museum consists of 21 departments which are divided by art period; 11 galleries, 2 libraries, and 12 conservation workshops.

 It holds some 780,000 art objects, spanning from classical archeology to modern art, with special focus on Polish painting.

<ref name="culture.pl/muzea"> </ref><ref name="muzeum/Zbiory"> </ref>
</item 3>

<item 4>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 4>

<item 5>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 5>

<item 6>
- **J. Robert Donnelly Husky Heritage Sports Museum:** UConn campus museum opened 2002; celebrates Huskies athletics with trophies, memorabilia, video displays,
and a basketball championship exhibit.
- **Jeonju National Museum:** South Korean national museum opened in 1990.
- **Croatian Natural History Museum:** Zagreb institution founded in 1846; Croatia’s largest natural-history museum, with over 2 million items and a public
scientific library.
- **National
</item 6>

<item 7>
Croatian Natural History Museum
The Croatian Natural History Museum (Croatian: "Hrvatski prirodoslovni muzej" ) is the oldest and biggest natural history museum and the main body for natural
history research, preservation and collection in Croatia.

 Located on Dimitrije Demeter Street in Gornji Grad, one of the oldest neighbourhoods of the Croatian capital Zagreb, it owns one of the biggest museum
collections in Croatia, with over 2 million artefacts, including over 1.1 million animal specimens.

 It was founded in 1846 as the "National Museum".

 The National Museum was later split up into five museums, three of which were in 1986 merged as departments of the newly named Croatian Natural History Museum.

 The museum contains a large scientific library open to the public, and publishes the first Croatian natural history scientific journal, "Natura Croatica".
</item 7>

<item 8>
List of Kerala cities by population
The article lists major cities in Kerala based on the total population in city corporations or municipalities and their outgrowths.

 This list is based on the latest census data.

 Population of cities after major mergers post to latest census are also included.
</item 8>

<item 9>
Artscape (festival)
Artscape is an annual art festival held in the Mount Royal neighborhood of Baltimore, Maryland in July.

 Since its first annual event in 1982, it has become the largest free arts festival in America.

 It has boasted acts such as Ray Charles, Aretha Franklin, and Matisyahu in the past, attracting over 350,000 people from the city, and surrounding areas.

 Film programming during Artscape is provided by Maryland Film Festival.

 There are artists in a variety of visual and performing media.

 Events are free and open to the public.
</item 9>

<item 10>
Alutiiq Museum
The Alutiiq Museum or Alutiiq Museum and Archaeological Repository is a non-profit museum and cultural center dedicated to preserving and sharing the cultural
traditions of the Koniag Alutiiq branch of Sugpiaq ~ Alutiiq of the Alaska Native people.

 The museum is a state-of-the-art facility and is located on the first floor of the "Alutiiq Center" of Kodiak, Alaska.

 Alutiiq Museum is one of three museums in Kodiak.

 The museum is the seventh museum in Alaska and the second "tribal museum" in the United States to be accredited.

 The museum provides tours of its exhibits, laboratory and collections storage facilities to educational groups.

 The museum will accept materials relevant to the prehistoric, historic, and contemporary cultural history of the Native peoples who settled the Koniag Alutiiq
Nation.

 Such materials include, but are not limited to, archaeological, ethnological, photographic, film, audio, archival, and natural history specimens.
</item 10>

<item 11>
Palace of Music (Miskolc)
The Palace of Music ("Zenepalota") is a building in Bartók square, Miskolc, Hungary.

 It is the building of the Béla Bartók Secondary School and the Béla Bartók Music Institute (a faculty of the University of Miskolc.)

 The Palace was designed by Gyula Waelder in Neo-baroque style and was built between 1926 and 1927.

 The construction was financed from USA loans, just like that of the Hotel Palace in Lillafüred and the Market Hall on Búza tér.
</item 11>

<item 12>
Lake Worth Historical Museum
The Lake Worth Historical Museum was established to serve as the repository to preserve the history and culture of the city of Lake Worth, Florida by
collecting, organizing and exhibiting artifacts, books, photographs, and other materials which record the development of Lake Worth and the cultural history of
the immediate surrounding area.

 The museum is located on the second floor of the Old Lake Worth City Hall at 414 Lake Avenue and is currently open on Wednesday and Friday from 1:00-4:00p.m.
</item 12>

<item 13>
Salzkammergut
The Salzkammergut is a resort area located in Austria.

 It stretches from the City of Salzburg eastwards along the Austrian Alpine Foreland and the Northern Limestone Alps to the peaks of the Dachstein Mountains,
spanning the federal states of Upper Austria, Salzburg, and Styria.

 The main river of the region is the Traun, a right tributary of the Danube.

 The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the
precious salt mines of the Habsburg Monarchy.

 It is a UNESCO World Heritage Site.
</item 13>

<item 14>
Alutiiq Museum
This cultural center features a gallery, storage for more than 190,000 local artifacts, including faunal materials, ethnobotanical samples, sediment samples,
field notes, photographs, and maps and a research laboratory.

 The Alutiiq Museum is a small repository, but we care for a very large collection with nearly 250,000 items.

 As a newly founded institution, the Alutiiq Museum sought to develop its policies and practices in professional ways.

 The Alutiiq Museum also uses its collections for community-building among the Alutiiq.

 The Alutiiq Museum is supported and governed by the Alutiiq Heritage Foundation and is dedicated to preserving and sharing Alutiiq heritage.
</item 14>

<item 15>
Harris Museum
The Harris Museum, Art Gallery & Preston Free Public Library is a Grade I listed museum building in Preston.
</item 15>

<item 16>
Imperial War Museum (disambiguation)
The Imperial War Museum is a British national museum organisation with branches at five locations in England.
</item 16>

<item 17>
Bonn
The Federal City of Bonn (] ) is a city on the banks of the Rhine in the German state of North Rhine-Westphalia, with a population of over 300,000.

 About 24 km south-southeast of Cologne, Bonn is in the southernmost part of the Rhine-Ruhr region, Germany's largest metropolitan area, with over 11 million
inhabitants.
</item 17>

<item 18>
University of California, Santa Barbara Library
The University of California, Santa Barbara Library is the university library system of the University of California, Santa Barbara in Santa Barbara,
California.

 The Library includes four facilities: Two libraries (the Main Library and the Music Library) and two annexes (Annex I and Annex II).

 The library has some three million print volumes, 30,000 electronic journals, 34,450 e-books, 900,055 digitized items, five million cartographic items
(including some 467,000 maps and 3.2 million satellite and aerial images), more than 3.7 million pieces of microform, 167,500 sound recordings, and 4,100
manuscripts.

 The Library states that it holds 3.2 mi of manuscript and archival collections.

 According to data collected by the American Library Association, as of July 2010 the UC Santa Barbara Library holds the 99th largest library collection in
America, reporting 2,948,999 volumes.
</item 18>

<item 19>
Animal Demography Unit
The Animal Demography Unit (ADU) is a formally recognized research unit of the University of Cape Town (UCT) located within the Department of Biological
Sciences of UCT.

 (The Department of Biological Sciences was formed from the merger of the Department of Botany and the Department of Zoology at the start of the 2013 academic
year).

 The Animal Demography Unit, popularly known as the ADU, was responsible for the management of the First and Second Southern African Bird Atlas Projects SABAP1
and SABAP2.

 The unit has submitted over eight million georeferenced biodiversity records to GBIF.
</item 19>

<item 20>
National Museum of Poland
"National Museum of Poland" is the common name for several of the country's largest and most notable museums. Poland's National Museum comprises several
independent branches, each operating a number of smaller museums.

 The main branch is the National Museum in Kraków (Polish: "Muzeum Narodowe w Krakowie" ), established in 1879 with permanent collections consisting of several
hundred thousand items – kept in big part at the Main Building (along the 3 Maja St.), but also in the eight of its divisions around the city.
</item 20>
=== END ITEM id=e9083cf9f33e8216 ===

=== ITEM id=2c3a9190d94bd539 ===
Gold sentences and facts:
Sentence 0: The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.
  Fact 0.0: The Sports Museum is also known as The Sports Museum of New England.
  Fact 0.1: The Sports Museum is a non-profit museum.
  Fact 0.2: The Sports Museum is currently located in the TD Garden.
  Fact 0.3: The TD Garden is in Boston, Massachusetts.
Sentence 1: TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.
  Fact 1.0: TD Garden is often called Boston Garden.
  Fact 1.1: TD Garden is often called "The Garden".
  Fact 1.2: TD Garden is a multi-purpose arena.
  Fact 1.3: TD Garden is in Boston, Massachusetts.
Sentence 2:  It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.
  Fact 2.0: TD Garden opened in 1995.
  Fact 2.1: TD Garden opened as a replacement for the original Boston Garden.
  Fact 2.2: TD Garden has been known as Shawmut Center.
  Fact 2.3: TD Garden has been known as FleetCenter.
  Fact 2.4: TD Garden has been known as TD Banknorth Garden.

Retrieved items:
<item 1>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 1>

<item 2>
Papa Murphy's Park
Papa Murphy's Park (formerly known as the Cal Expo Multi-Use Sports Field Facility and Bonney Field) is a sports venue located on the grounds of Cal Expo in
Sacramento, California.

 The soccer-specific stadium has a capacity of 11,569 and includes a full-sized (120 x 80 yard) soccer field.

 Papa Murphy's Park is the current home of Sacramento Republic FC soccer team and former home of PRO Rugby team, Sacramento Express.
</item 2>

<item 3>
- **J. Robert Donnelly Husky Heritage Sports Museum:** UConn campus museum opened 2002; celebrates Huskies athletics with trophies, memorabilia, video displays,
and a basketball championship exhibit.
- **Jeonju National Museum:** South Korean national museum opened in 1990.
- **Croatian Natural History Museum:** Zagreb institution founded in 1846; Croatia’s largest natural-history museum, with over 2 million items and a public
scientific library.
- **National
</item 3>

<item 4>
Fanattic Sports Museum
Fanattic Sports Museum (FSM) is a sports museum, dedicated to various types of sports and located in Ecospace Business Park, New Town, Kolkata, India.

 Established in January 2017, FSM is known as the first sports museum in Kolkata as well as in West Bengal.
</item 4>

<item 5>
Sports Museum of America
The Sports Museum of America (SmA) was the United States' first national sports museum dedicated to the history and cultural significance of sports in America.

 It opened in May 2008 and closed less than nine months later, in February 2009.
</item 5>

<item 6>
TD Garden
TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.

 It is named after its sponsor, TD Bank, a subsidiary of Canada's Toronto-Dominion Bank.

 It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.

 The arena is located directly above the MBTA's North Station.
</item 6>

<item 7>
Estonian Sports Museum
The Estonian Sports and Olympic Museum, founded in 1963 and modernised in 2001, is the largest sports museum in the Baltic states.

 The museum is located on Rüütli street in Tartu, Estonia and the museum has a small outpost in Otepää that concentrates on the Winter sports.

 Before 2016, Estonian Sports and Olympic Museum was named Estonian Sports Museum.
</item 7>

<item 8>
J. Robert Donnelly Husky Heritage Sports Museum
The J. Robert Donnelly Husky Heritage Sports Museum is a public museum located on the University of Connecticut's main campus at Storrs, Connecticut.

 The museum documents and celebrates UConn's intercollegiate athletics.

 Opening its doors on January 19, 2002, the 2,700-square-foot museum was named in honor of benefactor and 1940 Connecticut basketball and football captain J.
Robert (Bob) Donnelly (1971-2005).

 Exhibits include national and regional championship trophies, trading cards, photographs, and various sports memorabilia, as well as a six-screen video wall
replaying moments of triumph for the UConn Huskies.

 A life-size fiberglass sculpture of Jonathan the Husky, UConn's mascot, greets visitors at the museum entrance.

 The Connecticut Basketball Rotunda, featuring NCAA championship trophies and life-size cutouts of Ray Allen and Rebecca Lobo, is among the museum's permanent
exhibits.
</item 8>

<item 9>
Stadio del Ghiaccio Gianmario Scola
Stadio del Ghiaccio Gianmario Scola is an indoor sporting arena in Canazei, Italy.

 The capacity of the arena is 3,500 spectators.

 It is the home arena of the Sportiva Hockey Club Fassa ice hockey team of the Serie A ice hockey league.

 The arena also hosted games during the 1994 World Ice Hockey Championships along with the Forum di Assago in Milan and the PalaOnda in Bolzano.
</item 9>

<item 10>
Stax Museum of American Soul Music
The Stax Museum of American Soul Music is a museum located in Memphis, Tennessee, at 926 East McLemore Avenue, the former location of Stax Records.

 It is operated by Soulsville USA, which also operates the adjacent Stax Music Academy.
</item 10>

<item 11>
Vaillant Arena
Vaillant Arena (Eisstadion Davos) is an arena in Davos, Switzerland.

 It is primarily used for ice hockey and is the home arena of HC Davos.

 It holds 7,080 people, of which 3,280 are seated.

 Every year the Spengler Cup is played in this arena.
</item 11>

<item 12>
Springfield Park (Wigan)
Springfield Park was a multi-purpose stadium in Wigan, Greater Manchester.

 It was the home ground of Wigan Athletic F.C. until the club moved to the new JJB Stadium (now DW Stadium) after the 1998–99 season.

 At its largest, the stadium held 40,000.

 In its 102-year existence the ground only saw 32 years as a Football League venue, 11 years for Wigan Borough F.C. and 21 years for Wigan Athletic FC, before
it was demolished to make way for a housing estate in 1999.
</item 12>

<item 13>
Smith Fieldhouse
The George Albert Smith Fieldhouse is a 5,000 seat multi-purpose arena in Provo, Utah.

 Built in 1951, it is the home of the Brigham Young University Cougars volleyball teams and most home gymnastics meets.

 It was named for George Albert Smith, the eighth president of The Church of Jesus Christ of Latter-day Saints, who died the year the fieldhouse opened.

 Prior to the Marriott Center opening in 1971 it was home to the basketball teams.

 At that time, the arena held 10,500 people.

 Smith Fieldhouse also has a track and several offices used by BYU's athletic department.
</item 13>

<item 14>
The entries span parks, schools, museums, sports, communities, buildings, and natural sites. Highlights include Glacier National Park Fund’s conservation and
research support; major parks such as Crater Lake, North Cascades, and Great Smoky Mountains; museums in Los Angeles, Connecticut, South Korea, and Croatia;
diverse schools and districts; historic and modern urban landmarks; golf courses, mines, and amusement-ride makers; and sports teams and venues including
Sacramento Republic FC, TD Garden, and Camden Y
</item 14>

<item 15>
Sports Legends Museum at Camden Yards
Sports Legends Museum at Camden Yards was a non-profit sports museum in Baltimore, Maryland, United States, owned and operated by the Babe Ruth Birthplace &
Museum.

 It opened on May 14, 2005, with the daughter of celebrated baseball player Babe Ruth in attendance.

 After ten years of operation the museum closed abruptly on October 12, 2015 after failing to reach an agreement with the Maryland Stadium Authority for the
continued use of Camden Station.

 The 22000 sqft museum was adjacent to the main gate of Oriole Park at Camden Yards and has artifacts and interactive exhibits profiling Maryland’s sports
history.

 Exhibits included such area teams as the Baltimore Orioles, Baltimore Ravens, Baltimore Colts, Maryland Terrapins, Baltimore Elite Giants, Baltimore Black Sox,
and the Baltimore Blast.
</item 15>

<item 16>
Museum of Jurassic Technology
The Museum of Jurassic Technology is a museum located at 9341 Venice Boulevard in the Palms district of Los Angeles, California.

 It was founded by David Hildebrand Wilson and Diana Drake Wilson (husband and wife) in 1988.
</item 16>

<item 17>
Camden Yards Sports Complex
The Camden Yards Sports Complex is located in the center of Baltimore, Maryland.

 The complex is composed of multiple buildings and stadiums including Oriole Park at Camden Yards and M&T Bank Stadium.

 The two stadiums are home to the Baltimore Orioles of Major League Baseball and the Baltimore Ravens of the National Football League.

 The complex still houses the recently closed Sports Legends Museum at Camden Yards (a non-profit museum featuring Maryland sports teams).

 Along with the Sports Legends Museum, the Babe Ruth Birthplace and Museum is located approximately two blocks from the main entrance of Camden Yards at Eutaw
Street.

 Geppi's Entertainment Museum is also located in Camden Station, atop the Sports Legends at Camden Yards.

 The complex is more than museums and stadiums.

 It is a location for community events such as the Dew Tour's Panasonic Open in June 2007 and 2008, the Baltimore Marathon, and the African American Festival
which is held every year.
</item 17>

<item 18>
Jeonju National Museum
Jeonju National Museum is a national museum located in Jeonju, Jeollabuk-do, South Korea.

 It opened on October 26, 1990 as the ninth South Korean national museum.
</item 18>

<item 19>
The entries describe sports teams, venues, parks, and communities: Seattle Sounders FC 2, a Sounders reserve team founded in 2014; Charlotte Hornets; London
Skolars; Sacramento Republic FC, 2014 USL champions seeking MLS expansion; and several baseball, racing, and pipe-band organizations. Facilities include
Boston’s TD Garden, Braves Field site, and Camden Yards complex; BYU’s Smith Fieldhouse; Campeche’s Estadio Nelson Barrera; and Sacramento’s Papa
</item 19>

<item 20>
Basketball at the 2015 Pacific Games
Basketball at the 2015 Pacific Games in Port Moresby, Papua New Guinea was held at the BSP Arena and PNG Power Dome on 3–12 July 2015.
</item 20>
=== END ITEM id=2c3a9190d94bd539 ===

=== ITEM id=414921f0a66ca7de ===
Gold sentences and facts:
Sentence 0: Kelechukwu "Kele" Okereke (born 13 October 1981), also known by the mononym Kele, is a British musician, best known as the lead singer and rhythm guitarist of the indie rock band Bloc Party.
  Fact 0.0: Kelechukwu 'Kele' Okereke was born on 13 October 1981.
  Fact 0.1: Kelechukwu 'Kele' Okereke is also known by the mononym Kele.
  Fact 0.2: Kelechukwu 'Kele' Okereke is a British musician.
  Fact 0.3: Kelechukwu 'Kele' Okereke is best known as the lead singer and rhythm guitarist of the indie rock band Bloc Party.
Sentence 1: Jon Hume (born 6 November 1983) is the lead singer of Evermore.
  Fact 1.0: Jon Hume was born on 6 November 1983.
  Fact 1.1: Jon Hume is the lead singer of Evermore.
Sentence 2:  Jon is the eldest of the three brothers who make up the New Zealand band Evermore.
  Fact 2.0: Jon is the eldest of the three brothers.
  Fact 2.1: The three brothers make up the New Zealand band Evermore.
  Fact 2.2: Evermore is a New Zealand band.

Retrieved items:
<item 1>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 1>

<item 2>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 2>

<item 3>
Kele Okereke
Kelechukwu "Kele" Okereke (born 13 October 1981), also known by the mononym Kele, is a British musician, best known as the lead singer and rhythm guitarist of
the indie rock band Bloc Party.
</item 3>

<item 4>
Dann Hume
Dann Hume (born Daniel Benjamin Cobbe, 1 September 1987, Whangaparaoa, New Zealand) is a singer-songwriter and record producer.

 Hume is the youngest of three brothers (with Peter Hume and Jon Hume) who make up the alternative rock band, Evermore since 1999.
</item 4>

<item 5>
Onyx (Cornish band)
The Onyx or Onyx is a psychedelic rock band formed in Wadebridge, Cornwall, UK in 1965.

 Out of the ashes of Rick & The Hayseeds the band came to be known as The Onyx Set, named after an Onyx ring owned by original band member Mike Black-Borow.

 After various changes in the line-up they shortened their name to The Onyx and the classic line-up was formed.

 The band members were: guitarist Alan Hodge, who had previously played with various local bands such as The Buccaneers and The Fabulous Jaguars, vocalist Tony
Priest, bassist Dick Bland, keyboard player Steve Cotton and drummer Roger Dell.
</item 5>

<item 6>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
</item 6>

<item 7>
Running (Evermore song)
"Running" is the lead single by alternative rock band Evermore, taken from their second studio album, "Real Life" (July 2006).

 It was written by backing vocalist and drummer, Dann Hume.

 It was issued on 3 June, ahead of the album.

 It was co-produced by Jon with John Alagía (Dave Matthews Band, John Mayer).

 It peaked at No. 4 on their native RIANZ Singles Chart in New Zealand and No. 5 on their adopted country of Australia's ARIA Singles Chart.
</item 7>

<item 8>
The Hunter (EP)
The Hunter is the first EP (and follow up to the 2010 solo album "The Boxer") by Kele Okereke (under the professional name Kele), lead singer and rhythm
guitarist of the British rock band Bloc Party.

 It was released on 7 November 2011 by Wichita Recordings in the UK, set back a week from the original release date, and 3 days earlier on 4 November 2011 by
Wichita Recordings and Liberator Music in Australia.

 The first single released from the EP was "What Did I Do?

", which features guest vocals from Lucy Taylor.

 The music video was released on 13 September 2011, with the song released as a digital single in Japan 10 days later.
</item 8>

<item 9>
Light Surrounding You
"Light Surrounding You" is the second single by alternative rock band, Evermore, taken from their second studio album, "Real Life" (June 2006).

 It was written by Dann Hume, the group's drummer and lead singer and guitarists Jon Hume.

 The record is co-produced by Jon Hume.

 The song was released in October 2006 and peaked at No. 15 on the RIANZ Singles Chart in New Zealand and number one on the ARIA Singles Chart, making it
Evermore's most successful single in Australia.

 It was the first single by a New Zealand artist to top the Australian charts since "How Bizarre" by OMC in 1996.
</item 9>

<item 10>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 10>

<item 11>
The Lumineers
The Lumineers are an American folk rock/Americana band based in Denver, Colorado.

 The founding members are Wesley Schultz (lead vocals, guitar) and Jeremiah Fraites (drums, percussion).

 Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.

 Cellist and vocalist Neyla Pekarek joined the band in 2010.

 The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.

 The band's stripped back raw sound draws heavily from artists that influenced Schultz and Fraites such as Bruce Springsteen, Bob Dylan and Tom Petty.

 They are known for their energetic live shows and several international hit singles including "Ho Hey”, “Stubborn Love”, “Ophelia” and “Cleopatra”.

 The band has become one of the top touring bands in the U.S. and also sells out shows around the world.
</item 11>

<item 12>
Between the Lines (Evermore song)
"Between the Lines" is the first single by Evermore, taken from their third studio album "".

 Evermore's Jon Hume said that "Between the Lines was the first song to come out of a search for a new musical experience as a band."

 It was released as a free download on Evermore's official website on 10 November 2008.
</item 12>

<item 13>
Evermore (Evermore album)
Evermore is the self-titled international debut album by New Zealand rock band Evermore, which was also released in Australia and New Zealand on 12 March 2010.

 The album is a collection of songs from the band's entire history, as well as three new songs including the single "Underground".
</item 13>

<item 14>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 14>

<item 15>
Jon Hume
Jon Hume (born 6 November 1983) is the lead singer of Evermore.

 He is a singer-songwriter, multi-instrumentalist, Record Producer and Studio owner.

 Jon is the eldest of the three brothers who make up the New Zealand band Evermore.
</item 15>

<item 16>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 16>

<item 17>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 17>

<item 18>
Graph query row:
entity1: Jon Hume
entity2: Evermore
relationships: ['MEMBER_OF']
connected_entities: ['Jon Hume', 'Evermore']
</item 18>

<item 19>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 19>

<item 20>
He Will Have His Way
He Will Have His Way is a compilation album featuring male Australian and New Zealand musicians performing songs written by Neil Finn and Tim Finn (The Finn
Brothers), who are best known as members of Split Enz and Crowded House.

 It was released on 12 November 2010 and is a sequel to "She Will Have Her Way", a 2005 album featuring female Australian and New Zealand musicians.

 The two albums were later released together with extra tracks as the double CD "They Will Have Their Way".
</item 20>
=== END ITEM id=414921f0a66ca7de ===

=== ITEM id=792b3a1d15aa1a78 ===
Gold sentences and facts:
Sentence 0: Sasson Gabai (Hebrew: ששון גבאי‎ ‎ ; born 24 November 1947) is an Israeli actor.
  Fact 0.0: Sasson Gabai's Hebrew name is ששון גבאי.
  Fact 0.1: Sasson Gabai was born on 24 November 1947.
  Fact 0.2: Sasson Gabai is an Israeli actor.
Sentence 1:  Winner of an Ophir Award, Asia Pacific Screen Award (nominated), European Film Awards and Jerusalem Film Festival in 2007 as Best Actor in a highly acclaimed Israeli film "The Band's Visit".
  Fact 1.0: Sasson Gabai won an Ophir Award.
  Fact 1.1: Sasson Gabai was nominated for an Asia Pacific Screen Award.
  Fact 1.2: Sasson Gabai won a European Film Awards award.
  Fact 1.3: Sasson Gabai won a Jerusalem Film Festival award.
  Fact 1.4: These awards were won in 2007.
  Fact 1.5: The awards were for Best Actor.
  Fact 1.6: The award-winning role was in the highly acclaimed Israeli film The Band's Visit.
Sentence 2: The Band's Visit (Hebrew: ביקור התזמורת - "Bikur Ha-Tizmoret") is a 2007 Israeli film directed by Eran Kolirin.
  Fact 2.0: The Band's Visit is a 2007 Israeli film.
  Fact 2.1: The Band's Visit is written in Hebrew as ביקור התזמורת.
  Fact 2.2: The Hebrew title of The Band's Visit is Bikur Ha-Tizmoret.
  Fact 2.3: The Band's Visit was directed by Eran Kolirin.

Retrieved items:
<item 1>
Sh'Chur
Sh'Chur is a 1994 Israeli drama film starring Gila Almagor, Ronit Elkabetz and Hanna Azoulay-Hasfari.

 It was written by Hanna Azoulay Hasfari and directed by her partner Shmuel Hasfari.

 Sh'Chur received critical acclaim and was the 1994 official Israeli submission for the Academy Award for Best Foreign Language Film.

 It was also awarded the Ophir Award for best film by the Israeli Film and Television Academy.

 After its release, the film garnered various discussions in the Israeli press over its representation of the Moroccan community in Israel.
</item 1>

<item 2>
The entries cover filmmakers, artists and films. Takeshi Fukunaga’s debut, *Out of My Hand* (2015), won the LA Film Festival’s top prize and earned an
Independent Spirit nomination. Hou Hsiao-hsien, a Taiwan New Wave auteur, won Venice’s Golden Lion and Cannes’ Best Director award; his films include *The
Assassin*, *Dust in the Wind* and *The Time to Live and the Time to Die*. Cinematographer Mark Lee
</item 2>

<item 3>
Austrian director-screenwriter Stefan Ruzowitzky made *The Inheritors* (1998), Austria’s unsuccessful Oscar submission, and *The Counterfeiters* (2007), a WWII
drama about Nazi forgery at Sachsenhausen that won the foreign-language-film Oscar; Devid Striesow played Bernhard Krüger. German director Wolfgang Becker is
known for *Good Bye, Lenin!* (2003), starring Daniel Brühl and Katrin Saß. Other entries
</item 3>

<item 4>
The Promised Land (Sagol 59 album)
A live show recording was released digitally in April 2017 as "The Promised Land at The Deanery, Brooklyn NY 3-23-2017".

 Live in Cafe Bialik, Tel Aviv, a soundboard concert recording, was released July 4th, 2017.
</item 4>

<item 5>
The Farewell Party
The Farewell Party (Hebrew: מיתה טובה‎ ‎ Mita Tova) is a 2014 Israeli drama film about the use of a euthanasia device, directed by Tal Granit and Sharon Maymon.

 It was nominated for the Ophir Award for Best Film.

 The film was screened in the Venice Days section of the 71st Venice International Film Festival and has been selected to be screened in the Contemporary World
Cinema section at the 2014 Toronto International Film Festival.

 The film was also screened in the 44th edition of the International Film Festival Rotterdam, reaching the second place in the IFFR audience award.
</item 5>

<item 6>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 6>

<item 7>
Sasson Gabai
Sasson Gabai (Hebrew: ששון גבאי‎ ‎ ; born 24 November 1947) is an Israeli actor.

 Winner of an Ophir Award, Asia Pacific Screen Award (nominated), European Film Awards and Jerusalem Film Festival in 2007 as Best Actor in a highly acclaimed
Israeli film "The Band's Visit".
</item 7>

<item 8>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 8>

<item 9>
The Assassin (2015 film)
The Assassin (; or: "The Assassin Niè Yǐnniáng") is a 2015 wuxia film directed by Taiwanese director Hou Hsiao-hsien.

 A Taiwan/China/Hong Kong co-production, it was an official selection in the main competition section at the 2015 Cannes Film Festival.

 At Cannes, Hou won the award for Best Director.

 It was released in China and Hong Kong on 27 August, and a day later in Taiwan on 28 August 2015.

 It was selected as the Taiwanese entry for the Best Foreign Language Film at the 88th Academy Awards but it was not nominated.
</item 9>

<item 10>
Loveleen Tandan
Loveleen Tandan is an Indian film director and casting director.

 She is the "Co-Director: India" of the four time Golden Globe, seven time BAFTA Award and eight Academy Award winning (including best picture) "Slumdog
Millionaire" (2008), for which she shared a New York Film Critics Online Award, Rotterdam International Film Festival Award and Amanda Awards, Norway, of "Best
Director" with Danny Boyle.

 She has also been the Casting Director for several other films, including the Golden Lion winning and Golden Globe nominated "Monsoon Wedding" (2001) and the
BAFTA Award nominated "Brick Lane" (2007).

 She has been a Casting Consultant for the Gotham Award and Independent Spirit Award nominated film "The Namesake" (2007).
</item 10>

<item 11>
Beyond the Sea (1991 film)
Beyond the Sea (translit.

 Me'ever Layam) is a 1991 Israeli drama film directed by Jacob Goldwasser.

 It stars Aryeh Moskona, Dafna Rechter, Moti Giladi.

 The film, a family drama set in the 1960s, was critically acclaimed, and won the Ophir Award for Best Film.

 The film was selected as the Israeli entry for the Best Foreign Language Film at the 64th Academy Awards, but was not accepted as a nominee.
</item 11>

<item 12>
Yana's Friends
Yana's Friends (Hebrew: החברים של יאנה, "HaHaverim shel Yana"‎ ‎ ) is a 1999 Israeli film directed by Arik Kaplun.

 script editor: Savi Gabizon.

 Critically acclaimed, it won 10 Israeli Academy Awards including the Ophir Award for Best Picture.

 It also won the Crystal Globe at the Karlovy Vary International Film Festival in 1999.

 The film has a very rare 100% rating on the film website Rotten Tomatoes based on 30 reviews.
</item 12>

<item 13>
Shamal Sabri
He has proven himself over and over as an important player in Kurdistan's developing film industry and eventually earned the position of Artistic Director of
Duhok IFF in 2016.

 Shamal is the head of submission committee for films representing Iraq in the Asia Pacific Screen Awards.
</item 13>

<item 14>
The Band's Visit
The Band's Visit (Hebrew: ביקור התזמורת - "Bikur Ha-Tizmoret") is a 2007 Israeli film directed by Eran Kolirin.
</item 14>

<item 15>
No Names on the Doors
No Names on the Doors (Hebrew: אין שמות על הדלתות‎ ) is a 1997 Israeli drama directed by Nadav Levitan.

 The film was screened at the Berlin International Film Festival, the Montpellier Film Festival, the Shanghai International Film Festival, and the Melbourne
International Film Festival.

 It received two nominations for an Ophir Award in the categories of Best Actor and Best Screenplay.
</item 15>

<item 16>
Shamal Sabri
Shamal Sabri (Kurdish: شه‌مال سه‌بری), (born 9 November 1985), is an independent Kurdish award-winning film producer and Duhok International Film Festival
Artistic Director, graduated from Duhok University with BA in English Literature.

.

 He was born in the city of Duhok (Kurdish: دهوك) in Iraqi Kurdistan.

 Apart from being one of the co-founders of Duhok IFF in 2009, he has worked in many other fields of video productions, produced many commercials and music
videos in NV Production and Vin TV.

 Throughout his film carrier, he has contributed in many award-winning films as an assistant director, production manager, assistant producer and line producer.

 His latest contributions were in many films such as "Before Snowfall" by Hisham Zaman, "The Swallow" by Mano Khalil, "Memories on Stone" by Shawkat Amin Korki
and Michael by Kurdo Duski.
</item 16>

<item 17>
Hunting Elephants
Hunting Elephants (Hebrew: לצוד פילים‎ ‎ , "Latzud Pilim", "lit."

 To Hunt Elephants) is a 2013 Israeli crime comedy film directed by Reshef Levi.

 It stars, among others, Sasson Gabai, Moni Moshonov and Patrick Stewart.

 It was released to theaters in Israel on July 4, 2013.
</item 17>

<item 18>
Foxtrot (2017 film)
Foxtrot (Hebrew: פוֹקְסטְרוֹט‎ ‎ ) is a 2017 Israeli drama film directed by Samuel Maoz.

 It was screened in the competition section of the 74th Venice International Film Festival where it won the Grand Jury Prize Silver Lion.

 It was also screened in the Special Presentations section at the 2017 Toronto International Film Festival.

 It won the Ophir Award for Best Film, therefore becoming the Israeli entry for the Best Foreign Language Film at the 90th Academy Awards.
</item 18>

<item 19>
Joseph Cedar
Yossef (Joseph) Cedar (Hebrew: יוסף סידר; born August 31, 1968) is an Israeli film director and screenwriter.

 He has won a Silver Bear and an Ophir Award for Best Director, and an Ophir Award for writing a Best Screenplay.

 He also won the best screenplay award at the 2011 Cannes Film Festival for his film "Footnote" (2011).
</item 19>

<item 20>
The entries highlight acclaimed Israeli cinema: *The Band’s Visit* (2007), directed by Eran Kolirin, and *Hunting Elephants* (2013), Reshef Levi’s crime comedy
starring Sasson Gabai, Moni Moshonov and Patrick Stewart. *Yana’s Friends* (1999) won 10 Ophir Awards and Karlovy Vary’s Crystal Globe. Joseph Cedar won Cannes’
2011 screenplay prize for *Footnote
</item 20>
=== END ITEM id=792b3a1d15aa1a78 ===
