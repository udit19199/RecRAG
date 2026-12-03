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

This file has 2 items.

=== ITEM id=43bce26c1fffd776 ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: The race was revived by the Verizon IndyCar Series in 2016 after a hiatus of eleven years.
  Fact 1.1: The race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's open wheel races include a spectacular crash involving Johnny Rutherford in 1980.
  Fact 1.5: Phoenix's open wheel races include the final career victory for Indy legend Mario Andretti in 1993.
Sentence 2: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
  Fact 2.0: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus.
  Fact 2.1: Despite its title, the album A Modern Jazz Symposium of Music and Poetry does not contain any poetry.
  Fact 2.2: 'Scenes in the City' includes narration performed by Mel Stewart.
  Fact 2.3: The narration in 'Scenes in the City' was written by actor Lonne Elder with assistance from Langston Hughes.
  Fact 2.4: The composition 'Duke's Choice' re-appears, in updated form, as 'I X Love' on the 1963 album 'Mingus Mingus Mingus Mingus Mingus'.
  Fact 2.5: 'Nouroog', 'Duke's Choice' and 'Slippers' form the basis of the suite 'Open Letter to Duke' on 'Mingus Ah Um'.
Sentence 3: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 3.0: Arizona (Navajo: Hoozdo Hahoodzo; O'odham: Alĭ ṣonak) is a state in the southwestern region of the United States.
  Fact 3.1: Arizona is also part of the Western and the Mountain states.
  Fact 3.2: Arizona is the sixth largest and the 14th most populous of the 50 states.
  Fact 3.3: Arizona's capital and largest city is Phoenix.
  Fact 3.4: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 3.5: Arizona's other neighboring states are Nevada and California to the west.
  Fact 3.6: Arizona's other neighboring states are the Mexican states of Sonora and Baja California to the south and southwest.

Retrieved items:
<item 1>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 1>

<item 2>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 2>

<item 3>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 3>

<item 4>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 4>

<item 5>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 5>

<item 6>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 6>

<item 7>
Stuart Mitchell
Stuart Mitchell (21 December 1965 – August 2018) was a Scottish pianist and composer, best known for his "Seven Wonders Suite" (2001). "The Seven Wonders Suite"
has been recorded by The Prague Symphony Orchestra conducted by Mario Klemens. A performance of part of the suite was performed in The Dvorak Hall in Prague in
2005. This major symphonic work has placed Mitchell in The Classic FM Hall of Fame since 2005, and is regularly requested by their listeners.
</item 7>

<item 8>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 8>

<item 9>
At the Village Vanguard
At the Village Vanguard (subtitled You Took the Words Right Out of My Heart) is a live album by jazz drummer Paul Motian recorded at the Village Vanguard and
originally released on the German JMT label. Recorded in 1995 it features performances by Motian with Bill Frisell and Joe Lovano. The album was rereleased on
the Winter & Winter label in 2005.
</item 9>

<item 10>
Kansas City Symphony
The Kansas City Symphony (KCS) is a United States symphony orchestra based in Kansas City, Missouri. The current music director is conductor Michael Stern. The
Symphony performs at the Kauffman Center for the Performing Arts, located at 1601 Broadway Boulevard.
</item 10>

<item 11>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 11>

<item 12>
Frédéric Chopin
Chopin's music remains very popular and is regularly performed, recorded and broadcast worldwide. The world's oldest monographic music competition, the
International Chopin Piano Competition, founded in 1927, is held every five years in Warsaw. The Fryderyk Chopin Institute of Poland lists on its website over
eighty societies world-wide devoted to the composer and his music. The Institute site also lists nearly 1,500 performances of Chopin works on YouTube as of
January 2014.
</item 12>

<item 13>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 13>

<item 14>
J. Mark Scearce
J. Mark Scearce was born in Edina, Missouri and grew up in neighboring Kirksville. There he graduated high school in 1979, and attended Northeast Missouri State
University (now Truman State), graduating in 1983. At NMSU he triple-majored in music theory, horn performance, and philosophy & religion.
</item 14>

<item 15>
Juventas New Music Ensemble
The Juventas New Music Ensemble is an instrumental ensemble located in Boston, Massachusetts devoted to performing musical works by composers under the age of
35. Their programming focuses on composers who actively blur the boundaries between popular musical genres and traditional art music. Since its inception,
Juventas has received favorable reviews from several Boston publications.
</item 15>

<item 16>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 16>

<item 17>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 17>

<item 18>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 18>

<item 19>
WAJI
WAJI (95.1 FM) is a radio station broadcasting an adult contemporary format. Licensed to Fort Wayne, Indiana, United States, the station is currently owned by
Sarkes Tarzian, Inc.
</item 19>

<item 20>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 20>

<item 21>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 21>

<item 22>
Danny Jacobs (actor)
``Afro Circus / I Like to Move It, ''performing as King Julien XIII's singing voice, along with Marty (Chris Rock) (2012)
</item 22>

<item 23>
Jam Session (album)
Jam Session is a live album by American trumpeters Clifford Brown, Clark Terry and Canadian trumpeter Maynard Ferguson featuring tracks recorded in early 1954
and released on the EmArcy label. The album was recorded at the same session that produced Dinah Washington's "Dinah Jams" and is often credited to the Clifford
Brown All Stars.
</item 23>

<item 24>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 24>

<item 25>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 25>

<item 26>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 26>

<item 27>
Adult contemporary music
Artists contributing to this format include mainly soft rock/pop singers such as, Andy Williams, Johnny Mathis, Nana Mouskouri, Celine Dion, Julio Iglesias,
Frank Sinatra, Barry Manilow, Engelbert Humperdinck, and Marc Anthony.
</item 27>

<item 28>
Republic Day (India)
The main Republic Day celebration is held in the national capital, New Delhi, at the Rajpath before the President of India. On this day, ceremonious parades
take place at the Rajpath, which are performed as a tribute to India; its unity in diversity and rich cultural heritage.
</item 28>

<item 29>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 29>

<item 30>
1100 Bel Air Place
1100 Bel Air Place is an album of love songs performed by Julio Iglesias, and released by Columbia Records in 1984. It was the first of Iglesias' albums to be
performed largely in English, and it is generally considered his breakthrough album in English speaking markets.
</item 30>

<item 31>
Live from Austin, TX (Eric Johnson album)
Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City
Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of
Jimi Hendrix covers.
</item 31>

<item 32>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 32>

<item 33>
2002 Brazilian Grand Prix
The 2002 Brazilian Grand Prix (formally the XXXI Grande Prêmio Marlboro do Brasil) was a Formula One motor race held on 31 March 2002 at the Autódromo José
Carlos Pace, São Paulo, Brazil. It was the third round of the 2002 Formula One season and the thirty-first Brazilian Grand Prix. The 71-lap race was won by
Ferrari driver Michael Schumacher after starting from the second position. Ralf Schumacher finished second for the Williams team with David Coulthard third in a
McLaren.
</item 33>

<item 34>
Jalanan
Jalanan (“Streetside” in Bahasa Indonesia) is an award-winning 2013 feature-length Indonesian documentary film directed and produced by Daniel Ziv and featuring
Jakarta street musicians Bambang "Ho" Mulyono, Titi Juwariyah and Boni Putera. The movie follows the three musicians as they perform songs on Jakarta's commuter
buses, clash with the law and confront the tumultuous politics of modern-day Indonesia. It follows them back to their home villages in East Java and traces
their quest for legitimacy, identity and love in their adopted city of Jakarta.
</item 34>

<item 35>
Jakarta
Jakarta (/ dʒ əˈkɑːrtə /, Indonesian pronunciation: (dʒaˈkarta)), officially the Special Capital Region of Jakarta, is the capital of Indonesia, which was
formerly known as Batavia during Dutch East Indies and Sunda Kelapa during Sunda Kingdom. Located on the northwest coast of the world's most populous island of
Java, Jakarta is the center of economics, culture and politics of Indonesia, with a population of 10,075,310 as of 2014. Greater Jakarta metropolitan area,
which is known as Jabodetabek (a name formed by combining the initial syllables of Jakarta, Bogor, Depok, Tangerang and Bekasi), is the second largest urban
agglomeration and 2nd largest city area in the world after Tokyo, with a population of 30,214,303 inhabitants as of 2010 census. Jakarta's business
opportunities, as well as its potential to offer a higher standard of living, attract migrants from all over the Indonesian archipelago, making it a melting pot
of many communities and cultures.
</item 35>

<item 36>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 36>

<item 37>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 37>

<item 38>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 38>

<item 39>
Studio Sessions, New York 1962
Studio Sessions, New York 1962 is the third volume of "The Private Collection" a series of recordings made by American pianist, composer and bandleader Duke
Ellington for his personal collection which was first released on the LMR label in 1987 and later on the Saja label.
</item 39>

<item 40>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 40>

<item 41>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 41>

<item 42>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 42>

<item 43>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 43>

<item 44>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 44>

<item 45>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 45>

<item 46>
The End of It All
The End of It All is the 37th release by avant-folk/blues singer/songwriter Jandek, released by his own Corwood Industries label (#0775). It was his second of
four released in 2004. Jandek returns to electric guitar on the album, though his playing style and guitar tone sound like an electrified version of the
acoustic playing on "The Humility of Pain" and "The Place". It began a series of more romantically focused albums.
</item 46>

<item 47>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 47>

<item 48>
Opus de Jazz
Opus de Jazz (subtitled A Hi-Fi Recording for Flute, Vibes, Piano, Bass, Drums) is an album by American jazz vibraphonist Milt Jackson featuring performances
recorded in 1955 and released on the Savoy label.
</item 48>

<item 49>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 49>

<item 50>
Montevideo
In Montevideo, as throughout the Rio de Plata region, the most popular forms of music are tango, milonga and vals criollo. Many notable songs originated in
Montevideo including "El Tango supremo", La Cumparsita", La Milonga", "La Puñalada" and "Desde el Alma", composed by notable Montevideo musicians such as
Gerardo Matos Rodríguez, Pintín Castellanos and Rosita Melo. Tango is deeply ingrained in the cultural life of the city and is the theme for many of the bars
and restaurants in the city. Fun Fun' Bar, established in 1935, is one of the most important places for tango in Uruguay as is El Farolito, located in the old
part of the city and Joventango, Café Las Musas, Garufa and Vieja Viola. The city is also home to the Montevideo Jazz Festival and has the Bancaria Jazz Club
bar catering for jazz enthusiasts.
</item 50>

<item 51>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 51>

<item 52>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 52>

<item 53>
Cardillac
Cardillac is an opera by Paul Hindemith in three acts and four scenes. Ferdinand Lion wrote the libretto based on characters from the short story "Das Fräulein
von Scuderi" by E.T.A. Hoffmann.
</item 53>

<item 54>
Amulya
"The Times of India" called her performance a "versatile" one.
</item 54>

<item 55>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 55>

<item 56>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 56>

<item 57>
Carnival Road March
In Trinidad and Tobago the Road March title has been given out in every year since 1932 (with the exception of years affected by World War II when Carnival did
not take place). Scoring is based upon a rank - and - points system devised by a Carnival committee before the start of the parade. The Road March title is
among the most prestigious in Trinidad Carnival. The most such titles have gone to the Mighty Sparrow and Machel Montano with eight wins, Super Blue, with nine
wins, and the late Lord Kitchener, with ten. In the mid-1970s, women entered the calypso men 's oriented arena. Calypso Rose was the first female to win the
Trinidad Road March competition in 1977 with her song ``Gimme More Tempo ''. The following year with`` Come Leh We Jam'' she won the ``Calypso King
''competition, the first time a woman had received the award. The competition's title was changed to Calypso Monarch in her honour.
</item 57>

<item 58>
Genius + Soul = Jazz
Genius + Soul = Jazz is a 1961 album by Ray Charles featuring big band arrangements by Quincy Jones and Ralph Burns. Charles is accompanied by two groups drawn
from members of The Count Basie Band and from the ranks of top New York session players. It was recorded at the Rudy Van Gelder Studio in two sessions on
December 26 and 27, 1960 and originally released on the Impulse! label as Impulse! A–2.
</item 58>

<item 59>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 59>

<item 60>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 60>

<item 61>
The Jazz Skyline
The Jazz Skyline is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1956 and released on the Savoy label.
</item 61>

<item 62>
In the Heat of the Night (TV series)
The theme song, ``In the Heat of the Night, ''was recorded by Quincy Jones, and is usually paired with`` They Call Me Mr. Tibbs'' on albums. Bill Champlin of
the band Chicago sang the opening theme song for the television series.
</item 62>

<item 63>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 63>

<item 64>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 64>

<item 65>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 65>

<item 66>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 66>

<item 67>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 67>

<item 68>
Classical music
Classical music has often incorporated elements or material from popular music of the composer's time. Examples include occasional music such as Brahms' use of
student drinking songs in his Academic Festival Overture, genres exemplified by Kurt Weill's The Threepenny Opera, and the influence of jazz on early- and
mid-20th-century composers including Maurice Ravel, exemplified by the movement entitled "Blues" in his sonata for violin and piano. Certain postmodern,
minimalist and postminimalist classical composers acknowledge a debt to popular music.
</item 68>

<item 69>
1968 FIBA Intercontinental Cup
The 1968 FIBA Intercontinental Cup was the 3rd edition of the FIBA Intercontinental Cup for men's basketball clubs. It took place at Palestra and Spectrum,
Philadelphia. From the FIBA European Champions Cup participated Real Madrid and Simmenthal Milano, from the South American Club Championship participated
Botafogo, and from the NABL participated the Akron Wingfoots.
</item 69>

<item 70>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 70>

<item 71>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 71>

<item 72>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 72>

<item 73>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 73>

<item 74>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 74>

<item 75>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 75>

<item 76>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 76>

<item 77>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 77>

<item 78>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 78>

<item 79>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 79>

<item 80>
Paula Santiago
Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several
galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
</item 80>

<item 81>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 81>

<item 82>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 82>

<item 83>
Cynthia Ona Innis
Cynthia Ona Innis (born 1969) is an American painter, sculptor and visual artist raised in San Diego and based out of Oakland. Her work has been described as
"paintings one doesn't look at so much as immerse oneself in", as well as "sensual", "organic" and "science fiction-y" where "a futuristic heaven-meets-hell".
Innis graduated with a B.A. from the University of California at Berkeley and earned her post-graduate M.F.A. from Rutgers University in New Brunswick, New
Jersey. She has received the San Francisco Arts Commission Honorarium, the James D. Phelan Award in printmaking, a MacDowell Colony Fellowship and Residency
award, and the James D. Phelan Award in painting, among other awards and recognition.
</item 83>

<item 84>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 84>

<item 85>
Johnny Dare
Johnny Dare (born John William Caprefoli) is an American radio personality. He is host of "The Johnny Dare Morning Show" the morning show for 98.9 The Rock in
Kansas City, Missouri. He is one of the station's more prominent figures, and hosts the station's annual concert festival, Rockfest, which has grown to become
the biggest one-day concert event in the country.
</item 85>

<item 86>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 86>

<item 87>
M.F. Horn Two
M.F. Horn Two is a 1972 big band jazz album by Canadian jazz trumpeter Maynard Ferguson. It features cover versions of many songs that were popular in the years
leading up to its production, including: "Theme from Shaft" by Isaac Hayes, "Country Road" by James Taylor, "Mother" by John Lennon, "Spinning Wheel" by David
Clayton-Thomas and "Hey Jude" by The Beatles. It also features a track called "Free Wheeler" written by another highly regarded jazz trumpeter and flugelhorn
player, Kenny Wheeler.
</item 87>

<item 88>
Jazz Contemporary
Jazz Contemporary is an album by American jazz trumpeter Kenny Dorham featuring performances recorded in 1960 and released on the Time label. The album features
the recording debut of pianist Steve Kuhn.
</item 88>

<item 89>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 89>

<item 90>
2007 UCI Road World Championships
The 2007 UCI Road World Championships took place in Stuttgart, Germany, between September 25 and September 30, 2007. The event consisted of a road race and a
time trial for men, women and men under 23. Italian Paolo Bettini and Swiss Fabian Cancellara both won their second world championships in a row in the elite
men's road race and time trial respectively.
</item 90>

<item 91>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 91>

<item 92>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 92>

<item 93>
São Paulo Gay Pride Parade
São Paulo LGBTQ Pride Parade () is an annual gay pride parade that has taken place in Avenida Paulista, in the city of São Paulo, Brazil, since 1997. It is
South America’s largest Pride parade, and is listed by Guinness World Records as the biggest pride parade in the world starting in 2006 with 2.5 million people.
They broke the Guinness record in 2009 with four million attendees. They have kept the title from 2006 to at least 2016. They had five million attendants in
2017. As of 2019 it has three to five million each year. In 2010, the city hall of São Paulo invested 1 million reais in the parade. The event is the second
largest of the city, after only Formula One. According to the LGBT app Grindr, the gay parade of the city was elected the best in the world.
</item 93>

<item 94>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 94>

<item 95>
Duluth Superior Symphony Orchestra
The Duluth Superior Symphony Orchestra (DSSO) is an American orchestra based in Duluth, Minnesota. Founded in 1932 as the Duluth Civic Orchestra, it became the
city's first permanent symphony orchestra. In 2000, it performed the North American premiere of "Spring Symphony" by Chinese composer Xiao-Gang Ye. Since 1966,
the DSSO has performed at the Duluth Entertainment Convention Center (DECC) Auditorium. The orchestra's season runs from September to May each year.
</item 95>

<item 96>
Melbourne
Melbourne is typical of Australian capital cities in that after the turn of the 20th century, it expanded with the underlying notion of a 'quarter acre home and
garden' for every family, often referred to locally as the Australian Dream. This, coupled with the popularity of the private automobile after 1945, led to the
auto-centric urban structure now present today in the middle and outer suburbs. Much of metropolitan Melbourne is accordingly characterised by low density
sprawl, whilst its inner city areas feature predominantly medium-density, transit-oriented urban forms. The city centre, Docklands, St. Kilda Road and Southbank
areas feature high-density forms.
</item 96>

<item 97>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 97>

<item 98>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 98>

<item 99>
Central Park Brass
Central Park Brass is a performing Quintet formed in 2002 to play an annual series of brass chamber music concerts in New York City’s Central Park.
</item 99>

<item 100>
2015 Brazilian Grand Prix
The 2015 Brazilian Grand Prix (formally known as the Formula 1 Grande Prêmio Petrobras do Brasil 2015) was a Formula One motor race held at the Autódromo José
Carlos Pace in São Paulo, Brazil on 15 November 2015. It was the eighteenth race of the 2015 FIA Formula One World Championship, and marked the 44th running of
the Brazilian Grand Prix as a round of the World Championship since its inception in .
</item 100>
=== END ITEM id=43bce26c1fffd776 ===

=== ITEM id=1e0ae9625dd76212 ===
Gold sentences and facts:
Sentence 0: Andrew Lang  (31 March 1844 – 20 July 1912 ) was a Scottish poet, novelist, literary critic, and contributor to the field of anthropology. He is best known as a collector of folk and fairy tales. The Andrew Lang lectures at the University of St Andrews are named after him.
  Fact 0.0: Andrew Lang was born on 31 March 1844.
  Fact 0.1: Andrew Lang died on 20 July 1912.
  Fact 0.2: Andrew Lang was a Scottish poet.
  Fact 0.3: Andrew Lang was a Scottish novelist.
  Fact 0.4: Andrew Lang was a Scottish literary critic.
  Fact 0.5: Andrew Lang was a contributor to the field of anthropology.
  Fact 0.6: Andrew Lang is best known as a collector of folk and fairy tales.
  Fact 0.7: The Andrew Lang lectures at the University of St Andrews are named after Andrew Lang.
Sentence 1: Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for many tropes.
  Fact 1.0: Prince Prigio is a literary and comic fairy tale.
  Fact 1.1: Prince Prigio was written by Andrew Lang in 1889.
  Fact 1.2: Prince Prigio was illustrated by Gordon Browne.
  Fact 1.3: Prince Prigio draws in Andrew Lang's folklorist background for many tropes.

Retrieved items:
<item 1>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 1>

<item 2>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 2>

<item 3>
Prince Prigio
Prince Prigio is a literary and comic fairy tale written by Andrew Lang in 1889, and illustrated by Gordon Browne. It draws in Lang's folklorist background for
many tropes.
</item 3>

<item 4>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 4>

<item 5>
The Prince and the Pauper
The Prince and the Pauper is a novel by American author Mark Twain. It was first published in 1881 in Canada, before its 1882 publication in the United States.
The novel represents Twain's first attempt at historical fiction. Set in 1547, it tells the story of two young boys who are identical in appearance: Tom Canty,
a pauper who lives with his abusive father in Offal Court off Pudding Lane in London, and Prince Edward, son of King Henry VIII.
</item 5>

<item 6>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 6>

<item 7>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 7>

<item 8>
Graph query row:
person: Andrew Lang
date_of_death: 20 July 1912
</item 8>

<item 9>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 9>

<item 10>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 10>
=== END ITEM id=1e0ae9625dd76212 ===
