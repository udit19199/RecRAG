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

This file has 1 items.

=== ITEM id=694a1785e0258675 ===
Gold sentences and facts:
Sentence 0: "Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con Lola".
  Fact 0.0: 'Desde El Principio' also came to be the duo's final album for the Sony Music Entertainment label.
  Fact 0.1: The duo had been signed to the label for some fifteen years.
  Fact 0.2: The label went through a series of mergers in various forms.
  Fact 0.3: The label was at various times CBS Records Spain, Epic Records Spain, and CBS-Epic Spain.
  Fact 0.4: The label was eventually a sublabel of Sony Music Spain.
  Fact 0.5: Sony Music Spain is today a subsidiary of the multinational Sony BMG Music Entertainment conglomerate.
  Fact 0.6: In 2006, Azúcar Moreno returned to their previous label, EMI Music.
  Fact 0.7: In 2006, Azúcar Moreno released the album 'Bailando Con Lola' on EMI Music.
Sentence 1: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 1.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 1.1: Sony Music Entertainment is managed and operated by Sony Corporation of America (SCA).
  Fact 1.2: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 1.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 1.4: In 1938, ARC was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 1.5: In 1966, the company was reorganized to become CBS Records.
  Fact 1.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 1.7: In 1991, Sony renamed the company SME.
  Fact 1.8: Sony Music Entertainment is the world's second largest recorded music company, after Universal Music Group.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The Portolà party camped near the present-day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.5: The feast day of Saint Monica is actually May 4.
  Fact 3.6: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.7: The springs were the Kuruvungna Springs (Serra Springs).
  Fact 3.8: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 1>

<item 2>
Show Your Bones
Show Your Bones is the second studio album by American indie rock band Yeah Yeah Yeahs, released on March 22, 2006 by Interscope Records. The album was
nominated for a Grammy Award for Best Alternative Music Album in 2007.
</item 2>

<item 3>
Burning Man
Burning Man is organized by the Burning Man Project, a non-profit organization that, in 2014, succeeded a for - profit limited liability company (Black Rock
City, LLC) that was formed in 1997 to represent the event's organizers, and is now considered a subsidiary of the non-profit organization. In 2010, 51,515
people attended Burning Man. Attendance in 2011 was capped at 50,000 participants and the event sold out on July 24; the attendance rose to 70,000 in 2015.
Smaller regional events inspired by the principles of Burning Man have been held internationally; some of these events are also officially endorsed by the
Burning Man Project as regional branches of the event.
</item 3>

<item 4>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 4>

<item 5>
Iron Maiden
Iron Maiden were formed on Christmas Day in 1975 by bassist Steve Harris shortly after he left his previous group, Smiler. Harris attributes the band's name to
a film adaptation of The Man in the Iron Mask from the novel by Alexandre Dumas, the title of which reminded him of the iron maiden torture device. After months
of rehearsal, Iron Maiden made their debut at St. Nicks Hall in Poplar on 1 May 1976, before taking up a semi-residency at the Cart and Horses Pub in Maryland
Point, Stratford.
</item 5>

<item 6>
Carnival
Some Belgian cities hold Carnivals during Lent. One of the best-known is Stavelot, where the Carnival de la Laetare takes place on Laetare Sunday, the fourth
Sunday of Lent. The participants include the Blancs-Moussis, who dress in white, carry long red noses and parade through town attacking bystanders with confetti
and dried pig bladders. The town of Halle also celebrates on Laetare Sunday. Belgium's oldest parade is the Carnival Parade of Maaseik, also held on Laetare
Sunday, which originated in 1865.
</item 6>

<item 7>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 7>

<item 8>
Alt.music.hardcore
Alt.music.hardcore is the tenth studio LP by punk band 7 Seconds. It is composed of the 1982 Skins, Brains, and Guts 7" EP (1-9), the 1983 Committed for Life 7"
EP (10-16), and the 1985 Blast From the Past EP (17-18)
</item 8>

<item 9>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 9>

<item 10>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 10>

<item 11>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 11>

<item 12>
The End of It All
The End of It All is the 37th release by avant-folk/blues singer/songwriter Jandek, released by his own Corwood Industries label (#0775). It was his second of
four released in 2004. Jandek returns to electric guitar on the album, though his playing style and guitar tone sound like an electrified version of the
acoustic playing on "The Humility of Pain" and "The Place". It began a series of more romantically focused albums.
</item 12>

<item 13>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 13>

<item 14>
La La La (Never Give It Up)
"La La La (Never Give It Up)" is the debut single by Swedish singer and songwriter September. It was released on 2 June 2003 on Stockholm Records and is
featured on September's self-titled debut album, released in 2004. "La La La (Never Give It Up)" peaked at #8 on the Swedish single chart. As of December 2007,
it is ranked as #653 on Best place of all time on the Swedish charts.
</item 14>

<item 15>
Streetlight Manifesto
Streetlight Manifesto is an American Ska punk band from New Brunswick, New Jersey formed in 2002. They released their first album, "Everything Goes Numb", which
was distributed by Victory Records, on August 26, 2003. The band headlined and sold out their first concert at Rutgers University in New Brunswick, New Jersey
on December 9, 2003. Several of Streetlight Manifesto's members were well known in the New Jersey third wave ska community for their roles in past ska punk
bands from that area, primarily Kalnoky's Catch 22 and fellow New Jersey band One Cool Guy.
</item 15>

<item 16>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 16>

<item 17>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 17>

<item 18>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 18>

<item 19>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 19>

<item 20>
Blank Unstaring Heirs of Doom
Blank Unstaring Heirs of Doom is a "best of" recording by Jana Hunter in 2005. It is the first release on Devendra Banhart's Gnomonsong record label. The album
was recorded on two- and four-track recorders, and computers. Most of the recording was done by Jana herself in Texas.
</item 20>

<item 21>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 21>

<item 22>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 22>

<item 23>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 23>

<item 24>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 24>

<item 25>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 25>

<item 26>
Of Rivers and Religion
Of Rivers and Religion is an album by American folk musician John Fahey, released in 1972. It was his first recording on a major label (Reprise Records) and is
credited to John Fahey and His Orchestra. It marked a significant change from Fahey's previous releases, incorporating a backing band and performing songs and
arrangements in a Dixieland jazz style. Although Time picked it as one of the Top Ten albums of 1972, it was also a difficult album to market and had little
enthusiasm at Reprise.
</item 26>

<item 27>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 27>

<item 28>
Feist (singer)
Leslie Feist (born 13 February 1976), known professionally as Feist, is a Canadian indie pop singer - songwriter and guitarist, performing both as a solo artist
and as a member of the indie rock group Broken Social Scene.
</item 28>

<item 29>
These Are the Vistas
These Are the Vistas was the second studio album released by the jazz trio The Bad Plus, and the band's first album for a major label (Columbia Records). The
album was the listening public's first widespread opportunity to hear the band, which Jim Fusilli of the "Wall Street Journal" called a "jazz power trio with a
rock-and-roll heart." The album features several cover songs: Nirvanas "Smells Like Teen Spirit," Blondies "Heart of Glass," and Aphex Twins "Flim". In November
2009, NPR's "All Songs Considered" selected the album as one of the 50 "most important" recordings of the decade.
</item 29>

<item 30>
The Reaper (Grave Digger album)
The Reaper is the fifth studio album by the German Power metal and speed metal band Grave Digger. It was released on 2 November 1993 for the label GUN Records.
This was the band's return after a long , released seven years after their previous album "Stronger Than Ever".
</item 30>

<item 31>
KINT-FM
KINT-FM (93.9 FM) is licensed to serve El Paso, Texas. The station is currently owned by Entravision Communications. The station is airing a format called "La
Suavecita", licensed to El Paso. Its studio facilities are located on North Mesa Street/Highway 20 in northwest El Paso, and its transmitter is located atop the
Franklin Mountains in the El Paso city limits.
</item 31>

<item 32>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 32>

<item 33>
Ornament Records
Ornament Records is a German record label set up in 1972 by Siegfried A. "Ziggy" Christmann. It initially specialised in issuing live recordings of blues
artists who were touring Germany. Soon the label started releasing jazz and German (especially Moselle Franconian) folk music as well.
</item 33>

<item 34>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 34>

<item 35>
Place du Colonel Fabien
The headquarters of the French Communist Party, designed by the Brazilian communist and utilitarian architect Oscar Niemeyer is located here, as is a station of
the Paris Métro. Nearby is the former location of the medieval Gibbet of Montfaucon, a multi-tiered gibbet that was for most of its history outside Paris' city
walls.
</item 35>

<item 36>
Defunkt
Defunkt is a musical group founded by trombonist/singer Joseph Bowie 1978 in New York City, United States, and still active. Their music touches on elements of
punk rock, funk and jazz.
</item 36>

<item 37>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 37>

<item 38>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 38>

<item 39>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 39>

<item 40>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 40>

<item 41>
Twelve Days of Christmas
Twelve Days of Christmas The Adoration of the Magi. Fresco in the Lower Church of the Basilica of San Francesco d'Assisi in Assisi, Italy Observed by Christians
Type Christian Observances Varies by denomination, culture, and nation Date 25 December -- 5 January, inclusive Frequency annual Related to Christmas Day,
Christmastide, Twelfth Night, Epiphany, and Epiphanytide
</item 41>

<item 42>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 42>

<item 43>
Live at the Lighthouse (Elvin Jones album)
Live at the Lighthouse is a live album by jazz drummer Elvin Jones featuring performances recorded in 1972 at the Lighthouse Café in California, and released on
the Blue Note label. The album was originally released as a double LP and subsequently released on two CDs with additional material.
</item 43>

<item 44>
Ordinary Day (Dolores O'Riordan song)
"Ordinary Day" is the lead single taken from Dolores O'Riordan's debut album, "Are You Listening?". The single was the most added AAA track on US radio
stations. The single peaked at number two in Italy, number 1 in Croatia and number 10 in Lebanon.
</item 44>

<item 45>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 45>

<item 46>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 46>

<item 47>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 47>

<item 48>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 48>

<item 49>
Orpheus Club of Philadelphia
The Orpheus Club is a men's singing club based in Philadelphia, the largest city in the state of Pennsylvania, United States, and is the oldest of its kind in
the United States. It was founded on December 7, 1872, when twenty-two members performed at the Musical Fund Hall on Locust Street in Philadelphia.
</item 49>

<item 50>
777 (number)
Christian denominations consider seven to be a holy number because Genesis says that God rested on the 7th day and man was created on the 6th day. Because God
rested on the 7th day, that is the reason for the observance of the Hebrew Sabbath on the last day of the week. The 7th day of the week is indicated on the
Hebrew Lunar calendar containing 13 months of four weeks each. According to the American publication, the Orthodox Study Bible, 777 represents the threefold
perfection of the Trinity. The number 777, as triple 7, can be contrasted against triple 6, for the Number of the Beast as 666 (rather than variant 616).
</item 50>

<item 51>
Asturias Forum
On February 12, 2015, Francisco Álvarez-Cascos surprisingly announced he would not stand again as Asturias Forum's candidate and resigned to the presidency of
the party. Álvarez-Cascos was succeeded by Cristina Coto, while he went on to become the party's secretary-general.
</item 51>

<item 52>
Miami (Damien Saez album)
Miami also known as Miami - Holy Bible is a 2013 album by French singer-songwriter Damien Saez being his 8th studio album. It is credited on the album cover as
Saez. The album was recorded in Davout Studios and released on Wagram Records.
</item 52>

<item 53>
Kadayawan Festival
The Kadayawan Festival is an annual festival in the city of Davao in the Philippines. Its name derives from the friendly greeting "Madayaw", from the Dabawenyo
word "dayaw", meaning good, valuable, superior or beautiful. The festival is a celebration of life, a thanksgiving for the gifts of nature, the wealth of
culture, the bounties of harvest and serenity of living. It is held every third week of August.
</item 53>

<item 54>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 54>

<item 55>
Calle 7 (season 2)
The second season of Calle 7 began on Monday, August 3 of 2009. The new competitors were presented, and called "Challenging Team", they will team up to compete
against the well known "Team Calle 7" that includes the first season winner Francisco "Chapu" Puelles. The competition system is the same as the one utilized in
the first season; On Mondays and Wednesdays, the two teams compete in three events, each worth 100, 200 and 300 points. The winner of those days is saved from
competing in elimination, while the loser has to compete among themselves on Tuesdays and Thursdays to elect a nominated team member. The elimination
competition is on Fridays, and the loser leaves Calle 7 for ever. This season is formally presented Jean Philippe Cretton as the co-host of Calle 7.
</item 55>

<item 56>
Modelo Brewery
Modelo Brewery designed by the Cuban architect, Enrique Luis Varela, was built in 1948 for Compañia Ron Bacardi S.A.. Its address is Corner of Carretera Central
(at the corner of 52), Cotorro, Havana, Cuba. This industrial building marries the monumental proportions that are typical of Varela's works (such as Revolution
Square in Havana), with the energy of flow of a modern approach. The corner is smartly resolved as a cylinder that becomes a hinge between the two facades. One
side is dotted with small, reiterated windows and the other almost blank, marked by horizontal bands reminiscent of streamlined architecture.
</item 56>

<item 57>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 57>

<item 58>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 58>

<item 59>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 59>

<item 60>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 60>

<item 61>
Beyond Warped Live Music Series
Beyond Warped Live Music Series is a Dualdisc DVD/CD by the Huntington Beach, California punk rock band Guttermouth, released in 2005 by Immergent Records. The
DVD side of the disc contains a 9-song live performance by the band on the 2004 Warped Tour, filmed in high definition and mixed in 5.1 Dolby surround sound. It
also contains audio tracks of the studio album versions of each song from the setlist. The CD side of the disc contains the studio album versions of all 9 songs
from the setlist. Some of the songs are mistitled on the album sleeve and DVD menus.
</item 61>

<item 62>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 62>

<item 63>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 63>

<item 64>
More Protein
More Protein is a record label started by Boy George and Jeremy Healy in 1989. It was created after finding a label to release the Jeremy Healy produced E-Zee
Possee song Everything Starts With an 'E', which attained notoriety through its explicit discussion of drugs, proved impossible.
</item 64>

<item 65>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 65>

<item 66>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 66>

<item 67>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 67>

<item 68>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 68>

<item 69>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 69>

<item 70>
En lo Claro
En lo Claro () is the third and final studio album by Puerto Rican reggaeton performer Voltio, released on November 20, 2007 by Sony BMG. It received a
nomination for Best Latin Urban Album at the Grammy Awards of 2009.
</item 70>

<item 71>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 71>

<item 72>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 72>

<item 73>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 73>

<item 74>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 74>

<item 75>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 75>

<item 76>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 76>

<item 77>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 77>

<item 78>
São Paulo Gay Pride Parade
São Paulo LGBTQ Pride Parade () is an annual gay pride parade that has taken place in Avenida Paulista, in the city of São Paulo, Brazil, since 1997. It is
South America’s largest Pride parade, and is listed by Guinness World Records as the biggest pride parade in the world starting in 2006 with 2.5 million people.
They broke the Guinness record in 2009 with four million attendees. They have kept the title from 2006 to at least 2016. They had five million attendants in
2017. As of 2019 it has three to five million each year. In 2010, the city hall of São Paulo invested 1 million reais in the parade. The event is the second
largest of the city, after only Formula One. According to the LGBT app Grindr, the gay parade of the city was elected the best in the world.
</item 78>

<item 79>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 79>

<item 80>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 80>

<item 81>
Pete Townshend Live BAM 1993
Pete Townshend Live BAM 1993 is a live recording by Pete Townshend. The music was recorded at the Brooklyn Academy of Music, Brooklyn, N.Y., on 7 August 1993
and a double CD released 11 August 2003 by UK company Eel Pie Recording Productions Ltd. The concert took place during Townshend's "Psychoderelict" tour and the
CD features the entire "Psychoderlict" performance as well as selections from Townshend's catalogue.
</item 81>

<item 82>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 82>

<item 83>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 83>

<item 84>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 84>

<item 85>
Tittsworth
Jesse Tittsworth (born 26 February 1979), better known under his stage name Tittsworth, is an American DJ, producer, night club owner, and record label owner.
He has worked with the likes of Q-Tip, Theophilus London, Pitbull, Kid Sister and more. He has been featured on MTV, VIBE, Pitchfork, XLR8R, and countless other
outlets.
</item 85>

<item 86>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 86>

<item 87>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 87>

<item 88>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 88>

<item 89>
Dedication of Saints Peter and Paul
The Dedication of the Basilicas of the Apostles Peter and Paul is a feast day on the liturgical calendar of the Catholic Church, which is celebrated on 18
November.
</item 89>

<item 90>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 90>

<item 91>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 91>

<item 92>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 92>

<item 93>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 93>

<item 94>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 94>

<item 95>
We Are Acid Mothers Afrirampo!
We Are Acid Mothers Afrirampo! is an album by members of Afrirampo and Acid Mothers Temple, under the band name Acid Mothers Afrirampo.
</item 95>

<item 96>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 96>

<item 97>
International Day of the World's Indigenous Peoples
The International Day of the World's Indigenous People's is observed on 9 August each year to promote and protect the rights of the world's indigenous
population. This event also recognizes the achievements and contributions that indigenous people make to improve world issues such as environmental protection.
It was first pronounced by the General Assembly of the United Nations in December 1994, marking the day of the first meeting of the UN Working Group on
Indigenous Populations of the Subcommission on the Promotion and Protection of Human Rights, in 1982.
</item 97>

<item 98>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 98>

<item 99>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 99>

<item 100>
Café Coffee Day
Coffee Day Global Limited Cafe Coffee Day logo Trading name Café Coffee Day Type Subsidiary of Coffee Day Enterprises Limited Traded as BSE: 539436 NSE:
COFFEEDAY (parent company) ISIN INE335K01011 Industry Coffeehouse Founded 1996; 22 years ago (1996) Headquarters Coffee Day Square, Vittal Mallya Road,
Bengaluru, Karnataka, India Number of locations 1,556 (17 October 2015) Area served India, Austria, Czech Republic, Malaysia and Egypt Key people V.G.
Siddhartha (Chairman) Products Coffee Tea Pastries cappuccino beverages Smoothies Revenue ₹13.26 billion (US $210 million) (2015) Number of employees 5000 +
Parent Coffee Day Enterprises Limited Subsidiaries Café Emporio Coffee Day Fresh 'n Ground Coffee Day Xpress Coffee Day Take Away Coffee Day Exports Coffee Day
Perfect Coffee Day Beverages Website www.cafecoffeeday.com
</item 100>
=== END ITEM id=694a1785e0258675 ===
