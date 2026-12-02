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

=== ITEM id=c3dda841fd28f12e ===
Gold sentences and facts:
Sentence 0: Neon City (also known as Anno 2053 in Italy, Neonski Grad in Serbia) is a 1991 Canadian post-apocalyptic science fiction film directed by Monte Markham and written by Jeff Begun and Ann Lewis Hamilton, under the pseudonym Buck Finch.
  Fact 0.0: Neon City is also known as Anno 2053 in Italy.
  Fact 0.1: Neon City is also known as Neonski Grad in Serbia.
  Fact 0.2: Neon City is a 1991 Canadian film.
  Fact 0.3: Neon City is a post-apocalyptic science fiction film.
  Fact 0.4: Neon City was directed by Monte Markham.
  Fact 0.5: Neon City was written by Jeff Begun.
  Fact 0.6: Neon City was written by Ann Lewis Hamilton.
  Fact 0.7: Neon City's writing was credited under the pseudonym Buck Finch.
Sentence 1:  The cast includes Michael Ironside, Vanity, Lyle Alzado, Valerie Wildman, Nick Klar, Juliet Landau, Richard Sanders and Markham.
  Fact 1.0: Michael Ironside is in the cast of Neon City.
  Fact 1.1: Vanity is in the cast of Neon City.
  Fact 1.2: Lyle Alzado is in the cast of Neon City.
  Fact 1.3: Valerie Wildman is in the cast of Neon City.
  Fact 1.4: Nick Klar is in the cast of Neon City.
  Fact 1.5: Juliet Landau is in the cast of Neon City.
  Fact 1.6: Richard Sanders is in the cast of Neon City.
  Fact 1.7: Monte Markham is in the cast of Neon City.
Sentence 2: Lyle Martin Alzado (April 3, 1949 – May 14, 1992) was a professional American football defensive end of the National Football League famous for his intense and intimidating style of play.
  Fact 2.0: Lyle Martin Alzado was born on April 3, 1949.
  Fact 2.1: Lyle Martin Alzado died on May 14, 1992.
  Fact 2.2: Lyle Martin Alzado was a professional American football defensive end.
  Fact 2.3: Lyle Martin Alzado played in the National Football League.
  Fact 2.4: Lyle Martin Alzado was famous for his intense and intimidating style of play.

Retrieved items:
<item 1>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 1>

<item 2>
Nicholas Mele
Nicholas Mele is an actor who has starred in many movies and on television.

 His first movie role was in the 1976 movie "The Ritz".

 Other movie roles include "Some Kind of Hero" (1982) and "Young Doctors in Love" (1982).

 His most well-known film role was in the 1988 hit horror movie "" as Dennis Johnson.

 A year later, he reprised his role in the hit sequel "".

 His most recent movie is the 2003 film "The Great Gabble".
</item 2>

<item 3>
Michael Ola
Michael Ola (born April 19, 1988) is an American football offensive tackle for the Buffalo Bills of the National Football League (NFL).

 He played college football at Hampton University and attended Riverdale High School in Riverdale, Georgia.

 He has also been a member of the Jacksonville Sharks, Montreal Alouettes, Miami Dolphins, Chicago Bears, San Diego Chargers, Detroit Lions, Seattle Seahawks
and New York Giants.
</item 3>

<item 4>
Neon City
Neon City (also known as Anno 2053 in Italy, Neonski Grad in Serbia) is a 1991 Canadian post-apocalyptic science fiction film directed by Monte Markham and
written by Jeff Begun and Ann Lewis Hamilton, under the pseudonym Buck Finch.

 The cast includes Michael Ironside, Vanity, Lyle Alzado, Valerie Wildman, Nick Klar, Juliet Landau, Richard Sanders and Markham.
</item 4>

<item 5>
Various Positions (film)
Various Positions is a 2002 film by Vancouver, BC, lawyer and filmmaker Ori Kowarsky, starring Carly Pope and Tygh Runyan.

 "Various Positions" won the 2002 Prix de Montréal at the Montreal World Film Festival.

 Although the film takes its title from an album by (and Ira Nadel's biography of) Leonard Cohen, the subject of the film is not Cohen, nor does he have any
affiliation with the work.
</item 5>

<item 6>
The Whole Nine Yards (film)
The Whole Nine Yards is a 2000 American-Canadian crime comedy film directed by Jonathan Lynn and starring Bruce Willis, Matthew Perry, Amanda Peet, Michael
Clarke Duncan and Natasha Henstridge.

 The title derives from a popular expression of uncertain origin.

 A sequel, "The Whole Ten Yards", was released in 2004.
</item 6>

<item 7>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 7>

<item 8>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 8>

<item 9>
Robert Oliveri
Robert Dane Oliveri (born April 28, 1978) is a former American actor.

 He is best known for his portrayal of Nick Szalinski in the 1989 Disney film, "Honey, I Shrunk the Kids", for which he was nominated for a Young Artist Award
and a Saturn Award.

 He reprised the role in the 1992 sequel, "Honey, I Blew Up the Kid" and the 3D film, "Honey, I Shrunk the Audience".

 He is also known as Kevin, Winona Ryder's little brother, in Tim Burton's "Edward Scissorhands".
</item 9>

<item 10>
The Bears and I
The Bears and I is a 1974 American drama film directed by Bernard McEveety and written by John Whedon.

 The film stars Patrick Wayne, Chief Dan George, Andrew Duggan, Michael Ansara and Robert Pine.

 The film was released on July 31, 1974, by Buena Vista Distribution.
</item 10>

<item 11>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 11>

<item 12>
Deep Dark Canyon
Deep Dark Canyon is a 2012 American independent dramatic thriller film by husband and wife writer/director team Abe Levy and Silver Tree.

 The film stars Ted Levine, Nick Eversman and Spencer Treat Clark.

 The film was originally called "Lawless" and was shot on location in the rural town of Guerneville, California.
</item 12>

<item 13>
Ebenezer (film)
Ebenezer is a 1998 Canadian made-for-television re-telling of Charles Dickens' classic "A Christmas Carol" with Jack Palance giving a performance as Ebenezer
Scrooge, á la Western genre.

 After a half-century of screen presence, in one of Palance's final projects before his retirement.
</item 13>

<item 14>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 14>

<item 15>
Hercules, Prisoner of Evil
Hercules, Prisoner of Evil (Italian: "Ursus il terrore dei Kirghisi" , 'Ursus, Terror of the Kirghiz' ) is a 1964 Italian "peplum" film directed by Antonio
Margheriti and an uncredited Ruggero Deodato.

 Deodato, the official assistant director, replaced Margheriti as he was busy with the completion of the film "The Fall of Rome".

 Deodato actually directed most of the film in actuality but Margheriti was credited as the director.

 The film is filled with a variety of horrific themes and elements, featuring a killer werewolf, and is as much a horror film as it is a peplum.
</item 15>

<item 16>
Time Bombs
Time Bombs is a 2008 Canadian film produced by "Productions de la ruelle".
</item 16>

<item 17>
Graph query row:
creative_work: Neon City
alternate_titles: ['Anno 2053', 'Neonski Grad']
person: Lyle Martin Alzado
connection_to_work: None
related_person: Michael Ironside
related_person_connection_to_work: None
connection_between_people: None
</item 17>

<item 18>
Contraband (2012 film)
Contraband is a 2012 American crime thriller film directed by Baltasar Kormákur, starring Mark Wahlberg, Kate Beckinsale, Ben Foster, Caleb Landry Jones,
Giovanni Ribisi, Lukas Haas, Diego Luna and J. K. Simmons.

 The film is a remake of the 2008 Icelandic film "Reykjavík-Rotterdam" which Baltasar Kormákur starred in.

 It was released on January 13, 2012 in the United States by Universal Pictures.
</item 18>

<item 19>
Glen Steele
James Lendale Steele, Jr. ( ; born October 4, 1974) is a former professional American football defensive lineman who played his entire six-year National
Football League career with the Cincinnati Bengals who drafted him in the 1998 NFL Draft.

 He is also former All-American defensive end for the University of Michigan Wolverines football team and was a member of the undefeated national champion 1997
Michigan Wolverines football team.
</item 19>

<item 20>
Operation Diadem
Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by
the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.

 "Diadem" was supported by air attacks called Operation Strangle.

 The opposing force was the German 10th Army.
</item 20>
=== END ITEM id=c3dda841fd28f12e ===

=== ITEM id=63dd381c6e85dbcf ===
Gold sentences and facts:
Sentence 0:  Akrofuom is located in the Obuasi Municipal district of the Ashanti Region of Ghana.
  Fact 0.0: Akrofuom is located in the Obuasi Municipal district.
  Fact 0.1: The Obuasi Municipal district is in the Ashanti Region of Ghana.
Sentence 1: The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.
  Fact 1.0: The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.

Retrieved items:
<item 1>
Abbalagere
Abbalagere was previously a Tobacco growing village, but now farmers are growing more Aracanut and plantation crops.

 Paddy, maize, vegetables are major crops.

 Most of farmers in the village are medium land holders.

 The village is close to Shimoga city, so many employees commute daily between the city and the village for work.
</item 1>

<item 2>
Eric Aghimien
Eric Enomamien Aghimien is a Nigerian director, producer, screenwriter and editor.

 His debut feature film, "A Mile from Home" won awards at both the 2014 Africa Magic Viewers Choice Awards and the 10th Africa Movie Academy Awards.
</item 2>

<item 3>
Graph query row:
district: Obuasi Municipal district
region: Ashanti Region
</item 3>

<item 4>
Prempeh College
Prempeh College is an elite public secondary school for boys located in Kumasi, the capital city of the Ashanti Region, Ghana.

 The school was founded in 1949 by the Asanteman traditional authority, the British Colonial Government, the Methodist Church of Ghana and the Presbyterian
church of Ghana.

 The School is named after King of Ashanti, (Asantehene) Sir Osei Tutu Agyeman Prempeh II, who donated the land on which the school was built.

 It is the oldest government-assisted secondary school for boys in the Ashanti and was modeled on Eton College in England.

.

 The school topped matriculation at the Kwame Nkrumah University of Science and Technology in 2004 with 441 students admitted and in 2012, with 296 students
from the college admitted, and is considered to be one of the best secondary schools in Ghana.

 The School has won the National robotics championships a record three times between 2013 and 2016 and currently is the only school from Africa to have won the
International robofest World Championships.
</item 4>

<item 5>
Lagos
Lagos initially emerged as a port city which originated on a collection of islands, which are contained in the present day Local Government Areas (LGAs) of
Lagos Island, Eti-Osa, Amuwo-Odofin and Apapa; the islands are separated by creeks, fringing the southwest mouth of Lagos Lagoon, while protected from the
Atlantic Ocean by barrier islands and long sand spits such as Bar Beach, which stretch up to 100 km east and west of the mouth.

 Due to rapid urbanization, the city expanded to the west of the lagoon to include areas in the present day Lagos Mainland, Ajeromi-Ifelodun and Surulere.

 This led to the classification of Lagos into two main areas - the Island, which was the initial city of Lagos, before it expanded into the area known as the
Mainland.

 This city area was governed directly by the Federal Government through the "Lagos City Council", until the creation of Lagos State in 1967, which led to the
splitting of Lagos city into the present day seven Local Government Areas (LGAs), and an addition of other towns (which now make up 13 LGAs) from the then
Western Region, to form the state.
</item 5>

<item 6>
Tema
Tema is a city on the Bight of Benin and Atlantic coast of Ghana.

 It is located 25 km east of the capital city; Accra, in the region of Greater Accra, and is the capital of the Tema Metropolitan District.

 As of 2013, Tema is the eleventh most populous settlement in Ghana, with a population of approximately 161,612 people – a marked decrease from its 2005 figure
of 209,000.

 The Greenwich Meridian (00 Longitude) passes directly through the city.

 Tema is locally nicknamed the "Harbour Town" because of its status as Ghana's largest seaport.
</item 6>

<item 7>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi-Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo.

 It includes Ghana's southernmost location, Cape Three Points, where crude oil was discovered in commercial quantities in June 2007.

 The Western Region enjoys a long coastline that stretches from South Ghana's border with Ivory Coast to the Western region's boundary with the Central Region
on the east.
</item 7>

<item 8>
Ewe people
The Ewe people (Ewe: "Eʋeawó" , lit.

 "Ewe people"; or " Eʋedukɔ́ ", lit.

 "Ewe nation","Eʋenyigba" Eweland;) are an African ethnic group.

 They are the largest ethnic group in Togo (32%), the third largest ethnic group in Ghana (14%), and are a minority ethnic group in southern Benin, Ivory Coast
and Nigeria.

 They speak the Ewe language (Ewe: "Eʋegbe" ) which belongs to the Niger-Congo family of languages.

 They are related to other speakers of Gbe languages, such as, the Fon, Gen, Phla Phera, and the Aja people of Togo and Benin.
</item 8>

<item 9>
Obuasi Municipal District
The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.

 The capital of the Obuasi Municipality is Obuasi.
</item 9>

<item 10>
Akrofuom (Ghana parliament constituency)
Akrofuom is one of the constituencies represented in the Parliament of Ghana.

 It elects one Member of Parliament (MP) by the first past the post system of election.

 Akrofuom is located in the Obuasi Municipal district of the Ashanti Region of Ghana.
</item 10>

<item 11>
Dodi Papase
Dodi Papase is a town in the Volta Region of Ghana.

 With a population of approximately 5,254 ,Dodi Papase is the second-most-populous city in the Volta region of Ghana.

 It is located in eastern Ghana on the banks of the Asukawkaw River and is known for the Dodi Papase Community Secondary School, a second cycle institution
(senior high school).
</item 11>

<item 12>
Amka
Amka (Hebrew: עַמְקָה‎ ), also known in Arabic as Amqa (Arabic: عمقا‎ ‎ ), is a moshav in the Matte Asher Regional Council of Israel's Northern District, near
Acre.

 The location of the moshav roughly corresponds the former Arab village, depopulated during the 1948 Arab–Israeli War.

 Yemenite Jews, who arrived from the southern Arab country of Yemen, founded the village's successor Amka in 1949.

 In 2016 its population was 706 .
</item 12>

<item 13>
Ghorahi
Ghorahi (Nepali: घोराही उपमहानगरपालिका) is the largest sub-metropolitan and seventh largest city of Nepal.

 The city (formerly Tribhuvannagar) lies in Province no 5 in Mid-Western part of Nepal .

It is the largest city of Dang Deukhuri District of southwest Nepal.

 Located in the Inner Terai region, it lies 413 kilometres (257 mi) south-west of Nepal's capital Kathmandu and is one of the "Counter Magnets" being developed
as an alternative centre of growth to help ease the migration and population explosion in the Kathmandu metropolitan area.It is the largest city of Rapti Region
and is surrounded by the Sivalik in the south and Mahabharat range of Hills in the north.
</item 13>

<item 14>
Techimantia
Techimantia is a city located in the Tano District of the Brong Ahafo Region of Ghana.

 It is one of the large cities in the region.

 It is believed to be originally inhabited by Hunters for the Ashanti King from Kumasi.

 These Hunters originally settled in the region after they found that there were lots of elephants in the region which could be hunted for the Ashanti King.The
name of the King is Oti Ampem.Currently,the chief of the town is no more(dead).

The occupation of the people in the town is large scale tomatoes farming.Techimantia is one of the largest towns in the region but there are few productive or
government work in the town.This was attributed to the curse from Okomfo Anokye of the Ashanti Kingdom.
</item 14>

<item 15>
Oku people (Sierra Leone)
The Oku people, also commonly known as Oku Mohammedans or "Aku Mohammedans"in Sierra Leone and as the "Aku Marabou" or "Oku Marabou" in the Gambia, are an
ethnic group in Sierra Leone and the Gambia.

 The Oku people are the descendants of liberated Africans of Yoruba descent from Southwest Nigeria who were liberated or came to Sierra Leone as settlers in the
mid 19th century and formed a distinctive ethnic group The Oku are virtually all Muslims and are known for their conservative muslim population.

 The British colonial government provided official recognition to the Oku Mohammedan community as a distinctive community in Sierra Leone.

 Although the Sierra Leone government officially considered the Oku people as members of the Creole ethnic group, many Sierra Leoneans consider the Oku people
as a distinctive ethnic group.
</item 15>

<item 16>
Taifa, Accra
Taifa is a town in the Ga East Municipal District, a district in the Greater Accra Region of south-eastern Ghana near the capital Accra.

 Taifa is the twenty-sixth largest settlement in Ghana, in terms of population, with a population of 68,459 people.

 Taifa is located in the northwest suburbs area of Accra.

 It has a breakpoint on a railway line and a small park located on the northern edge of the location of the Taifa Ghana Atomic Energy Commission.

 At the Ghana 2000 census of 26 March 2000, the population was 26,145 inhabitants living in the city.

 Projections of 1 January 2007 estimated the population to be 48,927 inhabitants.

 In the census of 1984 there was only 1,009 inhabitants.

 The strong population growth of the Town is influenced by, among other things, a large number of illegal immigrants from west African countries who move to
towns and villages near the industrial town of Tema, just to find a job.
</item 16>

<item 17>
Presbyterian University College
The Presbyterian University College, Ghana is a partially private & public university located at Abetifi-Kwahu in the Eastern Region of Ghana.

 It is one of the new universities in Ghana granted accreditation by the National Accreditation Board.

 It was established by the Presbyterian Church of Ghana on 23 November 2003 and inaugurated on 27 March 2004 by the president of Ghana, John Agyekum Kufuor.
</item 17>

<item 18>
Knitting Factory Records
Knitting Factory Records is an independent American music label that is notable for promoting a variety of artists, including the music of deceased Nigerian
political activist Fela Kuti.

 The label promotes a variety of music artists including Ages and Ages, Ash Black Bufflo, Cuong Vu, Graham Haynes, Femi Kuti, Gary Lucas, Lumerians, Thomas
Chapin, Patrolled By Radar, Joe Morris, Rachid Taha, Seun Kuti, and Shilpa Ray and her Happy Hookers.
</item 18>

<item 19>
Tafo
Tafo is a town in Kumasi Metropolitan District in the Ashanti Region of Ghana near the regional capital Kumasi.

 Tafo is the thirtieth most populous settlement in Ghana, in terms of population, with a population of 60,919 people.

 Because of the town's population and housing development in recent years, it is debatable whether Tafo is still regarded as a separate town, or already a
suburb of Kumasi, the capital of the Ashanti region.

 The town is near Kumasi, with a distance of approximately 3.3 kilometers to the center of a similar name sounding village named New Tafo and must be
distinguished from Tafo.

 Tarkwa is located just 4.6 km away from Tafo.

 The city center of Kumasi is located approximately 9.8 kilometers away.

 Tafo is one of the urban constituencies of the Kumasi Metropolitan Assembly, the town's parliamentary candidate shall have one direct seat to the Parliament of
Ghana.
</item 19>

<item 20>
Ashanti Region
The Ashanti Region is located in south Ghana and is third largest of 10 administrative regions, occupying a total land surface of 24389 km2 or 10.2 per cent of
the total land area of Ghana.

 In terms of population, however, it is the most populated region with a population of 4,780,380 according to the 2010 census, accounting for 19.4% of Ghana’s
total population.

 The Ashanti Region is known for its major gold bar and cocoa production.

 The largest city and regional capital is Kumasi.
</item 20>
=== END ITEM id=63dd381c6e85dbcf ===

=== ITEM id=f36e8b05f424fbcb ===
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
2007 6 75 -- 107 Frieza Saga Season Four February 19 , 2008 6 108 -- 139 Garlic Jr. / Trunks / Androids Saga Season Five May 27 , 2008 6 140 -- 165 Imperfect
Cell / Perfect Cell Saga Season Six September 16 , 2008 6 166 -- 194 Cell Games Saga Season Seven November 11 , 2008 6 195 -- 219 Great Saiyaman / World
Tournament Saga Season Eight February 10 , 2009 6 220 -- 253 Babidi / Majin Buu Saga Season Nine May 19 , 2009 6 254 -- 291 Fusion / Kid Buu Saga Funimation
Dragon Box Z Sets ( edit ) Name Date Discs Episodes Dragon Box Z , Vol. 1 November 17 , 2009 6 1 -- 42 Dragon Box Z , Vol. 2 February 16 , 2010 6 43 -- 84
Dragon Box Z , Vol. 3 May 4 , 2010 6 85 -- 126 Dragon Box Z , Vol.
</item 1>

<item 2>
List of Dragon Ball Z episodes
? '' / `` No Match for the Androids '' `` Dare nimo Yatsura o Tomerarenai ... Zetto Senshi Zenmetsu ka ! ? '' ( 誰 に も 奴ら を 止め られ ない ... Z 戦士 全滅 か ! ? ) April 22
, 1992 September 28 , 2000 137 122 `` Piccolo 's Resolution ! ! The Last Measure in His Reserve '' / `` Last Ditch Effort '' `` Pikkoro no Ketsui ! ! Totteoki
no Saigo no Shudan '' ( ピッコロ の 決意 ! ! とっておき の 最後 の 手段 ) April 29 , 1992 September 29 , 2000 138 123 `` Walking Weapons of Mass Destruction ! ! The Artificial
Humans Draw Near Goku '' / `` Closing In '' `` Aruku Chōhakai Heiki ! !
</item 2>

<item 3>
List of Dragon Ball Z episodes
! ゴテンクス 吸収 ! ? ) May 24 , 1995 November 4 , 2002 266 251 `` For the Sake of the Entire Universe ... Return to Life , Son Goku '' / `` The Old Kai 's Weapon ''
`` Zen'uchū no Tame ni ... Yomigaere Son Gokū '' ( 全 宇宙 の ため に ... よみがえれ 孫悟空 ) May 31 , 1995 November 5 , 2002 267 252 `` The Miracle Happens Once ... Will the
Super Combination With Gohan Come About ? '' / `` Ready to Fuse ? '' `` Kiseki wa Ichido ... Naru ka Gohan to no Chōgattai '' ( 奇跡 は 一度 ... なる か 悟 飯 と の 超 合体 )
June 7 , 1995 November 6 , 2002 268 253 `` Merged ! !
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
! ブッ 飛べ ヤコン ) April 13 , 1994 October 18 , 2001 224 209 `` A Great Miscalculation ! ! Satan vs. Three Super-Warriors ! ? '' / `` Battle Supreme '' `` Daigosan !
! Satan tai Sannin no Chōsenshi ! ? '' ( 大 誤算 ! ! サタン VS3 人 の 超 戦士 ! ? ) April 20 , 1994 October 22 , 2001 225 210 `` Such Strong Kids ! ! No. 18 's Close Fight
! ? '' / `` Eighteen Unmasks '' `` Tsuyoi ze Chibikko ! ! Jūhachigō Daikusen ! ? '' ( 強い ぜ チビッコ ! ! 18 号 大 苦戦 ! ? )
</item 6>

<item 7>
List of Dragon Ball Z episodes
July 12 , 1989 October 25 , 1996 June 30 , 2005 ( re-dub ) 12 8 `` Catnap on the Serpentine Road Goku Takes a Tumble '' / `` Home For Infinite Losers '' (
Global Training ) `` Hebi no Michi de Inemuri Gokū ga Okkochiru '' ( 蛇 の 道 で い ねむり 悟空 が 落っこちる ) July 19 , 1989 November 1 , 1996 July 4 , 2005 ( re-dub ) 13 8
`` Hands Off ! Yama - sama 's Secret Fruit '' / `` Home For Infinite Losers '' ( Goz and Mez ) `` Te o Dasu na ! Enmasama no Himitsu no Kudamono '' ( 手 を 出す な !
</item 7>

<item 8>
List of Dragon Ball Z episodes
Season Episodes Japanese airdates English airdates Saiyan Saga 39 ( 1 -- 39 ) April 26 , 1989 -- March 7 , 1990 September 13 , 1996 -- September 20 , 1997 (
edited ) June 14 , 2005 -- August 18 , 2005 ( uncut ) Namek and Captain Ginyu Sagas 35 ( 40 -- 74 ) March 14 , 1990 -- January 16 , 1991 September 20 , 1997 --
April 4 , 1998 ( edited ) September 13 , 1999 -- September 20 , 1999 ( uncut ep. 68 -- 74 ) August 22 , 2005 -- October 10 , 2005 ( uncut ep. 40 -- 67 ) Frieza
Saga 33 ( 75 -- 107 ) January 23 , 1991 -- September 11 , 1991 September 21 , 1999 -- November 3 , 1999 Garlic Jr. , Trunks and Androids Sagas 32 ( 108 -- 139 )
September 18 ,
</item 8>

<item 9>
List of Dragon Ball Z episodes
2001 35 -- 67 ( 26 -- 53 edited ) Ginyu Force 000000002000 - 10 - 01 - 0000 October 1 , 2000 68 -- 74 ( 54 -- 60 edited ) Frieza 000000002001 - 12 - 11 - 0000
December 11 , 2001 75 -- 107 ( 61 -- 92 edited ) Garlic Jr . 5 000000002003 - 01 - 21 - 0000 January 21 , 2003 108 -- 117 ( 93 -- 102 edited ) Trunks 6
000000002000 - 09 - 26 - 0000 September 26 , 2000 118 -- 125 ( 103 -- 110 edited ) Androids 7 000000002003 - 02 - 11 - 0000 February 11 , 2003 126 -- 139 ( 111
-- 124 edited ) Imperfect Cell 8 000000002003 - 03 - 04 - 0000 March 4 ,
</item 9>

<item 10>
List of Dragon Ball Z episodes
! Yabō wa Yurusanai '' ( 待っ てろ バビディ ! ! 野望 は 許さ ない ) June 22 , 1994 October 31 , 2001 231 216 `` The Seal is Broken ! Out Comes the Vicious Majin Boo ! ! '' /
`` Magic Ball of Buu '' `` Toketa Fūin ! Deruzo Kyōaku Majin Bū ! ! '' ( 解け た 封印 ! 出る ぞ 凶悪 魔 人 ブウ ! ! ) June 29 , 1994 November 1 , 2001 232 217 `` I Wo n't
Allow the Revival ! ! A Kamehame - Ha of Resistance '' / `` Buu is Hatched ! '' `` Fukkatsu Sasenai ! ! Teikō no Kamehameha '' ( 復活 させない ! !
</item 10>

<item 11>
List of Dragon Ball Z episodes
! We 'll Make a Huge Genki Dama '' / `` Call to Action '' `` Saigo no Kibō ! ! Tsukuru ze Dekkai Genkidama '' ( 最後 の 希望 ! ! 作る ぜ でっかい 元気 玉 ) November 22 , 1995
March 26 , 2003 285 270 `` Ultra-Impressive ! ! The Genki Dama From Everyone is Finished '' / `` People of Earth Unite '' `` Chōkangeki ! ! Dekita ze Minna no
Genkidama '' ( 超 感激 ! ! でき た ぜ みんなの 元気 玉 ) November 29 , 1995 March 27 , 2003 286 271 `` Son Goku is Strongest After All ! ! Majin Boo is Eliminated '' / ``
Spirit Bomb Triumphant '' `` Yappari Saikyō Son Gokū ! !
</item 11>

<item 12>
List of Dragon Ball Z episodes
! '' ( セル よ ひざまずけ ! オレ は 超 ベジータ だ ! ! ) September 9 , 1992 October 26 , 2000 157 142 `` Dangerous Pride ! ! A Challenge to Cell 's Perfect Form '' / `` Hour of
Temptation '' `` Kiken na Puraido ! ! Kanzentai Seru eno Chōsen '' ( 危険 な プライド ! ! 完全 体 セル へ の 挑戦 ) September 16 , 1992 October 27 , 2000 158 143 `` I 'm So
Distraught ! ! Kururin 's Handiwork in Destroying No. 18 '' / `` Krillin 's Decision '' `` Ore Nayanjau ! ! Kuririn no Jūhachigō Hakai Kōsaku '' ( オレ 悩ん じゃう ! !
</item 12>

<item 13>
List of Dragon Ball Z episodes
( Saiyan Sized Secret ) `` Ima da Gokū ! Subete o Kaketa Saigo no Ōwaza '' ( いまだ 悟空 ! すべて を 賭け た 最後 の 大 技 ) December 20 , 1989 May 3 , 1997 August 4 , 2005 (
re-dub ) 32 24 `` Battle Power Times Ten ! ! Vegeta 's Great Metamorphosis '' / `` Vegeta ... Saiyan Style ! '' ( Spirit Bomb Away ! ) `` Sentōryoku Jūbai ! !
Bejīta Daihenshin '' ( 戦闘 力 10 倍 ! ! ベジータ 大 変身 ) January 17 , 1990 May 10 , 1997 August 8 , 2005 ( re-dub ) 33 25 `` Do n't Die , Father ! ! This is the Depth
of Gohan 's Power '' / `` Stop Vegeta Now ! ''
</item 13>

<item 14>
List of Dragon Ball Z episodes
2000 71 -- 74 ( 57 -- 60 edited ) The Summoning 20 000000002001 - 05 - 08 - 0000 May 8 , 2001 75 -- 77 ( 61 -- 63 edited ) Frieza Saga Transformation 21
000000002001 - 06 - 26 - 0000 June 26 , 2001 78 -- 81 ( 64 -- 66 edited ) Revealed 22 000000002001 - 07 - 10 - 0000 July 10 , 2001 82 -- 84 ( 67 -- 69 edited )
Death of a Prince 23 000000002001 - 08 - 21 - 0000 August 21 , 2001 85 -- 87 ( 70 -- 72 edited ) Clash 24 000000002001 - 08 - 14 - 0000 August 14 , 2001 88 --
90 ( 73 -- 75 edited ) Desperation 25 000000002001 - 09 - 04 - 0000 September 4 ,
</item 14>

<item 15>
List of Dragon Ball Z episodes
( ゴメン ね ロボット さん 砂漠 に 消え た 涙 . ) June 28 , 1989 October 18 , 1996 June 28 , 2005 ( re-dub ) 10 6 `` Do n't Cry , Gohan ! His First Fight '' / `` Gohan Makes a
Friend '' ( A New Friend ) `` Naku na Gohan ! Hajimete no Tatakai . '' ( 泣く な 悟 飯 ! はじめて の 闘い ) July 5 , 1989 October 18 , 1996 June 29 , 2005 ( re-dub ) 11 7
`` The Saiyans , Mightiest Warriors in the Universe , Awaken ! '' / `` Trouble on Arlia '' ( Terror on Arlia ) `` Uchūichi no Kyōsenshi Saiyajin Mezameru ! '' (
宇宙 一 の 強 戦士 サイヤ 人 めざめる ! )
</item 15>

<item 16>
List of Dragon Ball Z episodes
2 September 18 , 2003 26 148 -- 291 + TV Special 2 Season Box Sets ( United Kingdom ) ( edit ) Name Date Discs Episodes Dragon Ball Z Season 1 July 2 , 2012 6 1
-- 39 Dragon Ball Z Season 2 August 27 , 2012 6 40 -- 74 Dragon Ball Z Season 3 October 1 , 2012 6 75 -- 107 Dragon Ball Z Season 4 November 5 , 2012 6 108 --
139 Dragon Ball Z Season 5 January 7 , 2013 6 140 -- 165 Dragon Ball Z Season 6 March 4 , 2013 6 166 -- 194 Dragon Ball Z Season 7 May 13 , 2013 6 195 -- 219
Dragon Ball Z Season 8 July 15 , 2013 6 220 -- 253 Dragon Ball Z Season 9 October 21 ,
</item 16>

<item 17>
List of Dragon Ball Z episodes
! ) March 25 , 1992 September 25 , 2000 134 119 `` Too Late to Do Anything ! ? The Ultimate Weapons to Kill Goku '' / `` Goku 's Assassin '' `` Subete ga
Teokure ka ! ? Gokū o Korosu Saishū Heiki '' ( すべて が 手遅れ か ! ? 悟空 を 殺す 最終 兵器 ) April 1 , 1992 September 26 , 2000 135 120 `` Good Looks and Super Power ! ? No
Blind Spot on No. 18 '' / `` Deadly Beauty '' `` Kawaii Kao de Chōpawā ! ? Jūhachigō ni Shikaku Nashi '' ( カワイイ 顔 で 超 パワー ! ? 18 号 に 死角 なし ) April 15 , 1992
September 27 , 2000 136 121 `` Nobody Is Able to Stop Them ... Is This the End of the Z Warriors !
</item 17>

<item 18>
List of Dragon Ball Z episodes
The series was broadcast in eight separate near - continuous blocks ( 1 - 35 , 36 - 67 , 68 - 107 , 108 - 116 , 117 - 194 , 195 - 237 , 238 - 276 , and 277 -
291 ) , with breaks varying between four months to over a year between each block . In only one instance ( between episodes 194 and 195 ) was there actually
parity between the DVD release and the actual broadcast sequence in terms of the end of one `` season '' and the beginning of the next .
</item 18>

<item 19>
List of Dragon Ball Z episodes
2001 91 -- 93 ( 76 -- 78 edited ) Super Saiyan Goku 26 000000002001 - 10 - 16 - 0000 October 16 , 2001 94 -- 96 ( 79 -- 81 edited ) Eleventh Hour 27
000000002001 - 11 - 13 - 0000 November 13 , 2001 97 -- 100 ( 82 -- 85 edited ) Fall of a Tyrant 28 000000002001 - 11 - 13 - 0000 November 13 , 2001 101 -- 104 (
86 -- 89 edited ) Namek 's End 29 000000002001 - 12 - 11 - 0000 December 11 , 2001 105 -- 107 ( 90 -- 92 edited ) Black Water Mist 30 000000002002 - 01 - 08 -
0000 January 8 , 2002 108 -- 110 ( 93 -- 95 edited ) Garlic Jr .
</item 19>

<item 20>
List of Dragon Ball Z episodes
バブルス 君 を つかまえろ ) September 13 , 1989 January 10 , 1997 July 14 , 2005 ( re-dub ) 20 14 `` The Saiyan Legend Reborn ! Goku 's Roots '' / `` The Legend of the
Saiyans '' ( Goku 's Ancestors ) `` Yomigaeru Saiyajin Densetsu ! Gokū no Rūtsu '' ( よみがえる サイヤ 人 伝説 ! 悟空 の ルーツ ) September 20 , 1989 January 17 , 1997 July 18 ,
2005 ( re-dub ) 21 15 `` Come Forth , Shen Long ! The Saiyans Finally Arrive on Earth '' / `` A Black Day for Planet Earth '' ( Counting Down ) `` Ide yo
Shenron ! Saiyajin Tsui ni Chikyū Tōchaku '' ( いでよ 神龍 !
</item 20>
=== END ITEM id=f36e8b05f424fbcb ===

=== ITEM id=08344ef353a779f1 ===
Gold sentences and facts:
Sentence 0: Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.
  Fact 0.0: Elizabeth Austin was born in 1958.
  Fact 0.1: Elizabeth Austin is an American writer.
  Fact 0.2: Elizabeth Austin lives in Oak Park, Illinois.
Sentence 1:  She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".
  Fact 1.0: Elizabeth Austin has also written for The Washington Monthly.
  Fact 1.1: Elizabeth Austin has also written for Ladies Home Journal.
  Fact 1.2: Elizabeth Austin has also written for Good Housekeeping.
  Fact 1.3: Elizabeth Austin has also written for Self.
  Fact 1.4: Elizabeth Austin has also written for Shape.
Sentence 2: Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight fitness) and became the number one women's fitness magazine.
  Fact 2.0: Shape is a monthly English language fitness magazine.
  Fact 2.1: Shape was started by Weider Publications in 1981.
  Fact 2.2: Shape was founded by Christine MacIntyre.
  Fact 2.3: Christine MacIntyre is a pioneer in women's free weight fitness.
  Fact 2.4: Shape became the number one women's fitness magazine.

Retrieved items:
<item 1>
Anais Zanotti
Anais Zanotti (born January 8, 1986 in Saint-Tropez) is a French model and stunt woman of French and Italian ancestry who lives in Miami, Florida.

 She has been featured in magazines such as "Playboy", "FHM", "Maxim", "GQ", "Cosmopolitan", "Vogue", and "People", Men's Fitness magazine, Muscle and Fitness,
Women Fitness magazine and more.

 She has over 40 magazine covers.

 Zanotti is also a certified skydiver with over 1250 jumps.GS .
</item 1>

<item 2>
Judy Mazel
Judy Mazel (December 20, 1943 – October 12, 2007) was the American weight loss advocate and author of the ""The Beverly Hills Diet"", which became a 1981 best
seller and a nationwide diet craze.

 Judy Mazel was a devout practicing Jew and was raised in a conservative Ashkenazi Jewish home.
</item 2>

<item 3>
Tennis (magazine)
TENNIS is an American sports magazine owned by the Sinclair Broadcast Group.

 There are eight issues per year covering the world of tennis.

 The "tennis.com" website is an offshoot of the magazine and part of the same media company.
</item 3>

<item 4>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 4>

<item 5>
Bicycling (magazine)
Bicycling is a cycling brand published by Rodale, Inc. in Emmaus, Pennsylvania.

 "Bicycling" claims to be the world’s largest cycling magazine.
</item 5>

<item 6>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
</item 6>

<item 7>
Ingrid Romero
Ingrid Romero (born July 10, 1985) is an international fitness model, fitness competitor, and fitness coach.

 Training & Fitness Magazine called her "one of the most recognized faces in the fitness industry," and "one of the most accomplished female fitness stars
ever."
</item 7>

<item 8>
Elle (magazine)
Elle is a worldwide lifestyle magazine of French origin that focuses on fashion, beauty, health, and entertainment.

 "Elle" is also the world's best-selling fashion magazine.

 It was founded by Pierre Lazareff and his wife Hélène Gordon in 1945.

 The title, in French, means "she" or "her".
</item 8>

<item 9>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 9>

<item 10>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 10>

<item 11>
Wendy Austin
Dr Wendy Elizabeth Austin Hewitt, Wendy Austin is a BBC journalist and broadcaster in BBC Northern Ireland, and former presenter of BBC Radio Ulster’s current
affairs programme "Talkback".
</item 11>

<item 12>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 12>

<item 13>
Memphis Sport
Memphis Sport is a sports and fitness magazine featuring articles on local and regional teams, players and events.

 In addition, "Memphis Sport" focuses on health and fitness for an active lifestyle.

 The magazine debuted in Memphis, Tennessee in July 2006.

 Local franchises covered include the University of Memphis Tigers, Memphis Redbirds, Mississippi Riverkings and Tennessee Titans.
</item 13>

<item 14>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 14>

<item 15>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 15>

<item 16>
Muscle &amp; Fitness (British magazine)
Muscle & Fitness is a British fitness magazine, which contains articles on strength and fitness training, diet plans and strategies for men and women, and tips
and advice.
</item 16>

<item 17>
Michael Yessis
Michael Yessis is a teacher, sports performance trainer, biomechanist, and author.

 He earned a Ph.D. from the University of Southern California.

 He has done work translating, adapting, and implementing sports training methodology from the former Soviet Union, including work by Yuri Verkhoshansky,
Anatoliy Bondarchuk, and Vladimir Issurin, for over fifty years.

 Yessis has worked extensively with professional and amateur athletes, including Marv Marinovich, Evander Holyfield, Dianne DeNecochea, Jose Luiz Barbosa, and
others in over 50 years of active work.

 Yessis worked with the Los Angeles Rams and Los Angeles Raiders professional football teams, as well as Team USA Volleyball.

 Muscle & Fitness Magazine referred to Yessis as a “legendary biomechanist.”
</item 17>

<item 18>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 18>

<item 19>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 19>

<item 20>
Scott Poulson-Bryant
Scott Poulson-Bryant is an award-winning American journalist and author.

 One of the co-founding editors of Vibe magazine in 1992 (and the editor who gave the magazine its name), Poulson-Bryant's journalism, profiles, reviews, and
essays have appeared in such publications as the "New York Times", "the Village Voice", "Rolling Stone", "Spin", "Essence", "Ebony", and "The Source".

 He is the author of "HUNG: A Meditation on the Measure of Black Men in America" (published by Doubleday Books in 2006) and a novel called "The VIPs".
</item 20>
=== END ITEM id=08344ef353a779f1 ===

=== ITEM id=dc227e92b20bf9b3 ===
Gold sentences and facts:
Sentence 0: Dollree Mapp was an employee in the illegal gambling rackets dominated by Cleveland rackets kingpin Shon Birns . On May 23 , 1957 , police officers in Cleveland , Ohio , received an anonymous tip by phone that Virgil Ogletree , a numbers operator who was wanted for questioning in the bombing of rival numbers racketeer and future boxing promoter Don King 's home three days earlier , might be found at Mapp 's house , as well as illegal betting slips and equipment employed in the `` California Gold '' numbers operation set up by Mapp 's boyfriend Edward Keeling . Three officers went to the home and asked for permission to enter , but Mapp , after consulting her lawyer by telephone , refused to admit them without a search warrant . Two officers left , and one remained , watching the house from across the street .
  Fact 0.0: Dollree Mapp was an employee in the illegal gambling rackets.
  Fact 0.1: The illegal gambling rackets were dominated by Cleveland rackets kingpin Shon Birns.
  Fact 0.2: On May 23, 1957, police officers in Cleveland, Ohio, received an anonymous tip by phone.
  Fact 0.3: The anonymous tip said Virgil Ogletree might be found at Dollree Mapp's house.
  Fact 0.4: Virgil Ogletree was a numbers operator.
  Fact 0.5: Virgil Ogletree was wanted for questioning in the bombing of Don King's home three days before the tip.
  Fact 0.6: Don King was a rival numbers racketeer.
  Fact 0.7: Don King was a future boxing promoter.
  Fact 0.8: The anonymous tip said illegal betting slips might be found at Dollree Mapp's house.
  Fact 0.9: The anonymous tip said equipment employed in the "California Gold" numbers operation might be found at Dollree Mapp's house.
  Fact 0.10: The "California Gold" numbers operation was set up by Dollree Mapp's boyfriend Edward Keeling.
  Fact 0.11: Edward Keeling was Dollree Mapp's boyfriend.
  Fact 0.12: Three officers went to Dollree Mapp's home.
  Fact 0.13: The three officers asked for permission to enter the home.
  Fact 0.14: Dollree Mapp consulted her lawyer by telephone.
  Fact 0.15: Dollree Mapp refused to admit the officers without a search warrant.
  Fact 0.16: Two officers left.
  Fact 0.17: One officer remained, watching the house from across the street.

Retrieved items:
<item 1>
Mapp v. Ohio
On May 23 , 1957 , police officers in Cleveland , Ohio , received an anonymous tip by phone that Virgil Ogletree , a numbers operator who was wanted for
questioning in the bombing of rival numbers racketeer and future boxing promoter Don King 's home three days earlier , might be found at Mapp 's house , as well
as illegal betting slips and equipment employed in the `` California Gold '' numbers operation set up by Mapp 's boyfriend Edward Keeling . Three officers went
to the home and asked for permission to enter , but Mapp , after consulting her lawyer by telephone , refused to admit them without a search warrant . Two
officers left , and one remained , watching the house from across the street . Thirteen hours later , four cars full of police arrived and knocked on the door .
When she did n't answer , they forced the door . Mapp asked to see the alleged warrant and was shown a piece of paper which she snatched away from an officer ,
putting it inside her dress . The officers struggled with Mapp and recovered the piece of paper which was not seen by her or her lawyers again , and was not
introduced as evidence in any of the ensuing court proceedings .
</item 1>

<item 2>
Mapp v. Ohio
When asked about the warrant during oral argument at the Supreme Court , the Cleveland prosecutor arguing the case cautiously deflected the question , which the
court did not press . As the search of Mapp 's second - floor , 2 - bedroom apartment began , police handcuffed her for being belligerent . The police searched
the house thoroughly , and discovered Ogletree , who was subsequently cleared on the bombing charge , hiding in the apartment of the downstairs tenant , Minerva
Tate . In the search of Mapp 's apartment and in a footlocker in the basement of the house police found a quantity of `` California Gold '' betting slips and
paraphernalia . They also found a pistol and a small quantity of pornographic books and pictures which Mapp stated a previous tenant named Morris Jones had left
behind .
</item 2>

<item 3>
Mapp v. Ohio
Ohio Supreme Court reversed . Court membership Chief Justice Earl Warren Associate Justices Hugo Black Felix Frankfurter William O. Douglas Tom C. Clark John M.
Harlan II William J. Brennan , Jr . Charles E. Whittaker Potter Stewart Case opinions Majority Clark , joined by Warren , Black , Douglas , Brennan Concurrence
Black Concurrence Douglas Concurrence Stewart Dissent Harlan , joined by Frankfurter , Whittaker Laws applied U.S. Const . amends. IV , XIV This case overturned
a previous ruling or rulings Wolf v. Colorado ( 1949 ) Mapp v. Ohio , 367 U.S. 643 ( 1961 ) , was a landmark case in criminal procedure , in which the United
States Supreme Court decided that evidence obtained in violation of the Fourth Amendment , which protects against `` unreasonable searches and seizures , '' may
not be used in state law criminal prosecutions in state courts , as well as in federal criminal law prosecutions in federal courts as had previously been the
law .
</item 3>

<item 4>
Mapp v. Ohio
Supreme Court voted 5 - 3 in favor of Mapp . The Court overturned the conviction , and five justices found that the States were bound to exclude evidence seized
in violation of the 4th Amendment . This ruling officially applied the exclusionary rule to the states . See also ( edit ) United States Bill of Rights Fruit of
the poisonous tree Exclusionary rule References ( edit ) Jump up ^ Zotti , Priscilla . Injustice for All ( Peter Lang , 2005 ) . Jump up ^ Mapp v. Ohio , 367
U.S. 643 ( U.S. 1961 ) . Jump up ^ Duignan , Brian ( 2012 - 05 - 25 ) . `` Mapp v. Ohio '' . Encyclopædia Britannica Online . Encyclopædia Britannica Inc .
Retrieved March 19 , 2014 . Jump up ^ https://www.law.cornell.edu/supremecourt/text/367/643#writing - Jump up ^ Williams , Bob . `` Dolly Mapp Sheds Glamour Gal
Role '' , Cleveland Call and Post , Nov.
</item 4>

<item 5>
Mapp v. Ohio
Place ( 1983 ) United States v. Sharpe ( 1985 ) Seizure of premises awaiting warrant Illinois v. McArthur ( 2001 ) Detention incident to search Michigan v.
Summers ( 1981 ) Muehler v. Mena ( 2005 ) Bailey v. United States ( 2013 ) Detention during vehicle stop Pennsylvania v. Mimms ( 1977 ) Maryland v. Wilson (
1997 ) Rodriguez v. United States ( 2015 ) Excessive force Tennessee v. Garner ( 1985 ) Graham v. Connor ( 1989 ) Scott v. Harris ( 2007 ) Plumhoff v. Rickard (
2014 ) Remedies Exclusionary rule Origins Adams v. New York ( 1904 ) Weeks v. United States ( 1914 ) Silverthorne Lumber Co. v. United States ( 1920 )
Impeachment exception Agnello v. United States ( 1925 ) Walder v. United States ( 1954 ) United States v. Havens ( 1980 ) James v. Illinois ( 1990 ) Good -
faith exception United States v.
</item 5>

<item 6>
Mapp v. Ohio
ISBN 0 - 8204 - 7267 - 0 . External links ( edit ) Wikisource has original text related to this article : Mapp v. Ohio Archival source documents relating to the
Mapp case at Cleveland Memory Dollree Mapp , Who Defied Police Search in Landmark Case , Is Dead - New York Times `` Supreme Court Landmark Case Mapp v. Ohio ''
from C - SPAN 's Landmark Cases : 12 Historic Supreme Court Decisions ( hide ) United States 4th Amendment case law Scope of the Fourth Amendment What
constitutes a search ? Ex parte Jackson ( 1878 ) Boyd v. United States ( 1886 ) Gouled v. United States ( 1921 ) Burdeau v. McDowell ( 1921 ) Hester v. United
States ( 1924 ) United States v. Lee ( 1927 ) Olmstead v. United States ( 1928 ) Goldman v. United States ( 1942 ) On Lee v. United States ( 1952 ) Abel v.
United States ( 1960 ) Silverman v. United States ( 1961 ) Lewis v.
</item 6>

<item 7>
Mapp v. Ohio
Bustamonte ( 1973 ) United States v. Matlock ( 1974 ) Illinois v. Rodriguez ( 1990 ) Georgia v. Randolph ( 2006 ) Fernandez v. California ( 2014 ) Plain view
Coolidge v. New Hampshire ( 1971 ) Arizona v. Hicks ( 1987 ) Horton v. California ( 1990 ) Minnesota v. Dickerson ( 1993 ) Vehicle searches Carroll v. United
States ( 1925 ) Chambers v. Maroney ( 1970 ) Cardwell v. Lewis ( 1974 ) Arkansas v. Sanders ( 1979 ) United States v. Ross ( 1982 ) California v. Carney ( 1985
) Florida v. Jimeno ( 1991 ) California v. Acevedo ( 1991 ) Wyoming v. Houghton ( 1999 ) Florida v. White ( 1999 ) Collins v. Virginia ( 2018 ) Searches
incident to arrest Agnello v. United States ( 1925 ) Harris v. United States ( 1947 ) Trupiano v. United States ( 1948 ) United States v.
</item 7>

<item 8>
In *Mapp v. Ohio* (1961), the U.S. Supreme Court reversed Dollree Mapp’s Ohio conviction for possessing obscene materials. Cleveland police forcibly searched
her home after she refused entry without a warrant; they found the materials, but the purported warrant was never produced. In a 5–3 decision, the Court held
that the Fourth Amendment’s protection against unreasonable searches and seizures applies to the states through the Fourteenth Amendment, and illegally obtained
evidence cannot be used in state criminal
</item 8>

<item 9>
Mapp v. Ohio
Ramsey ( 1977 ) United States v. Montoya De Hernandez ( 1985 ) United States v. Flores - Montano ( 2004 ) `` Special needs '' searches : Checkpoints Michigan
Department of State Police v. Sitz ( 1990 ) City of Indianapolis v. Edmond ( 2000 ) Illinois v. Lidster ( 2004 ) `` Special needs '' searches : Students ,
employees , and patients New Jersey v. T.L.O.
</item 9>

<item 10>
Mapp v. Ohio
§ 1983 Monroe v. Pape ( 1961 ) Malley v. Briggs ( 1986 ) ( hide ) Incorporation against States Unreasonable search and seizure Wolf v. Colorado ( 1949 ) Rochin
v. California ( 1952 ) Irvine v. California ( 1954 ) Elkins v. United States ( 1960 ) Mapp v. Ohio ( 1961 ) Warrant requirements Ker v. California ( 1963 )
Aguilar v. Texas ( 1964 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Mapp_v._Ohio&oldid=819300745 '' Categories : United States Supreme Court
decisions that overrule a prior Supreme Court decision Cuyahoga County , Ohio United States Supreme Court cases United States Fourth Amendment case law 20th
century American trials 1961 in United States case law Incorporation case law American Civil Liberties Union litigation United States Supreme Court cases of the
Warren Court Cleveland Division of Police Hidden categories : Articles needing additional references from October 2017 All articles needing additional
references Talk Contents About Wikipedia Simple English Edit links This page was last edited on 8 January 2018 , at 16 : 31 .
</item 10>

<item 11>
Mapp v. Ohio
Counselman v. Hitchcock ( 1892 ) Hale v. Henkel ( 1906 ) Terry v. Ohio ( 1968 ) United States v. Mendenhall ( 1980 ) Florida v. Royer ( 1983 ) United States v.
Jacobsen ( 1984 ) INS v. Delgado ( 1984 ) Michigan v. Chesternut ( 1988 ) Brower v. County of Inyo ( 1989 ) California v. Hodari D. ( 1991 ) Florida v. Bostick
( 1991 ) Soldal v. Cook County ( 1992 ) United States v. Drayton ( 2002 ) Brendlin v. California ( 2007 ) Fourth Amendment standing Jones v. United States (
1960 ) Rakas v. Illinois ( 1978 ) Minnesota v. Olson ( 1990 ) Minnesota v. Carter ( 1998 ) Byrd v. United States ( 2018 ) Probable Cause Dumbra v. United States
( 1925 ) Brinegar v. United States ( 1949 ) Draper v. United States ( 1959 ) Aguilar v.
</item 11>

<item 12>
Mapp v. Ohio
Mapp was arrested , charged , and cleared on a misdemeanor charge of possessing numbers paraphernalia ; but several months later , after she refused to testify
against Shon Birns , Edward Keeling and their associates at their trial that October for the attempted shakedown of Don King , she was prosecuted for possession
of the books , found guilty at a 1958 trial of `` knowingly having had in her possession and under her control certain lewd and lascivious books , pictures ,
and photographs in violation of 2905.34 of Ohio 's Revised Code '' , and sentenced to one to seven years in prison . Mapp then appealed her case to the Supreme
Court , on the grounds that the police had no probable cause to suspect her of having the books . She stated that the 4th Amendment should be incorporated to
the state and local level . She argued that the police could n't use the books as evidence in trial because they were found without a warrant and therefore
illegally recovered . Mapp is the first to call upon this law . Decision ( edit ) The U.S. Supreme Court voted 5 - 3 in favor of Mapp .
</item 12>

<item 13>
Mapp v. Ohio
Mapp v. Ohio - wikipedia Mapp v. Ohio Jump to : navigation , search Mapp v. Ohio Supreme Court of the United States Argued March 29 , 1961 Decided June 19 ,
1961 Full case name Dollree Mapp v. State of Ohio Citations 367 U.S. 643 ( more ) 81 S. Ct. 1684 ; 6 L. Ed . 2d 1081 ; 1961 U.S. LEXIS 812 ; 86 Ohio L. Abs. 513
; 16 Ohio Op . 2d 384 ; 84 A.L.R. 2d 933 Prior history Defendant convicted , Cuyahoga County , Ohio Court of Common Pleas ; affirmed , Ohio Court of Appeals ;
affirmed , Ohio Supreme Court 166 N.E. 2d 387 ( Ohio 1960 ) Subsequent history Rehearing denied , 368 U.S. 871 ( 1961 ) Holding The Fourth Amendment prohibition
against unreasonable searches and seizures , as applied to the states through the Fourteenth , excludes unconstitutionally obtained evidence from use in
criminal prosecutions . Ohio Supreme Court reversed .
</item 13>

<item 14>
Mapp v. Ohio
United States ( 1961 ) Lewis v. United States ( 1966 ) Hoffa v. United States ( 1966 ) Katz v. United States ( 1967 ) Terry v. Ohio ( 1968 ) United States v.
White ( 1971 ) California Bankers Association v. Schultz ( 1974 ) Smith v. Maryland ( 1979 ) Walter v. United States ( 1980 ) United States v. Knotts ( 1983 )
United States v. Place ( 1983 ) Illinois v. Andreas ( 1983 ) United States v. Jacobsen ( 1984 ) Oliver v. United States ( 1984 ) United States v. Karo ( 1984 )
California v. Ciraolo ( 1986 ) Dow Chemical Co.
</item 14>

<item 15>
Mapp v. Ohio
Ciraolo ( 1986 ) Dow Chemical Co. v. United States ( 1986 ) United States v. Dunn ( 1987 ) California v. Greenwood ( 1988 ) Florida v. Riley ( 1989 ) Skinner v.
Railway Labor Executives Ass'n ( 1989 ) United States v. Verdugo - Urquidez ( 1990 ) United States v. Bond ( 2000 ) Kyllo v. United States ( 2001 ) Illinois v.
Caballes ( 2005 ) United States v. Jones ( 2012 ) Florida v. Jardines ( 2013 ) Klayman v. Obama ( 2013 ) ACLU v. Clapper ( 2013 ) What constitutes a seizure ?
</item 15>

<item 16>
The material combines a Fourth Amendment case outline—covering searches, seizures, warrants, exceptions, and remedies—with *Mapp v. Ohio*’s application of the
exclusionary rule to states. It surveys the Constitution and Bill of Rights: drafting, ratification, amendments, landmark cases, archival history, and extensive
bibliographies. It also includes reference indexes on U.S. government, legislation, military affairs, history, geography, society, and the American Old West.
</item 16>

<item 17>
Mapp v. Ohio
Illinois ( 1990 ) Good - faith exception United States v. Leon ( 1984 ) Massachusetts v. Sheppard ( 1984 ) Illinois v. Krull ( 1987 ) Herring v. United States (
2009 ) Davis v. United States ( 2011 ) Independent source Segura v. United States ( 1984 ) Murray v. United States ( 1988 ) Inevitable discovery Nix v. Williams
( 1984 ) Attenuation Wong Sun v. United States ( 1963 ) Utah v. Strieff ( 2016 ) No - knock searches Hudson v. Michigan ( 2006 ) Use outside criminal trials
Kaufman v. United States ( 1969 ) United States v. Calandra ( 1974 ) Stone v. Powell ( 1976 ) INS v. Lopez - Mendoza ( 1984 ) Pennsylvania Board of Probation
and Parole v. Scott ( 1998 ) Civil suit Federal Bivens v. Six Unknown Named Agents ( 1971 ) Anderson v. Creighton ( 1987 ) State 42 U.S.C.
</item 17>

<item 18>
Mapp v. Ohio
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Mapp v. Ohio
23 , 1957 , p. 1 . Jump up ^ http://www.infoplease.com/us/supreme-court/cases/ar19.html Further reading ( edit ) Long , Carolyn ( 2006 ) . Mapp v. Ohio :
Guarding Against Unreasonable Searches and Seizures . University Press of Kansas . ISBN 0 - 7006 - 1441 - 9 . Stewart , Potter ( 1983 ) . `` The Road to Mapp v.
Ohio and beyond : The Origins , Development and Future of the Exclusionary Rule in Search - and - Seizure Cases '' . Columbia Law Review . 83 ( 6 ) : 1365 --
1404 . doi : 10.2307 / 1122492 . JSTOR 1122492 . Zotti , Priscilla H. Machado ( 2005 ) . Injustice for All : Mapp vs. Ohio and the Fourth Amendment . New York :
Peter Lang . ISBN 0 - 8204 - 7267 - 0 .
</item 19>

<item 20>
Mapp v. Ohio
The Supreme Court accomplished this by use of a principle known as selective incorporation ; in Mapp this involved the incorporation of the provisions , as
interpreted by the Court , of the Fourth Amendment which are applicable only to actions of the federal government into the Fourteenth Amendment due process
clause which is applicable to actions of the states . Contents ( hide ) 1 Circumstances of the case 2 Decision 3 See also 4 References 5 Further reading 6
External links Circumstances of the case ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( October 2017 ) ( Learn how and when to remove this template message )
Dollree Mapp was an employee in the illegal gambling rackets dominated by Cleveland rackets kingpin Shon Birns .
</item 20>
=== END ITEM id=dc227e92b20bf9b3 ===
