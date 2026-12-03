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

=== ITEM id=f9db8982f84c6e24 ===
Gold sentences and facts:
Sentence 0: Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie Richmond which was recorded in 1957 and first released on the Jubilee label.
  Fact 0.0: Mingus Three is also referred to as Trio.
  Fact 0.1: Mingus Three is an album by American bassist, composer and bandleader Charles Mingus.
  Fact 0.2: Mingus Three features pianist Hampton Hawes.
  Fact 0.3: Mingus Three features drummer Dannie Richmond.
  Fact 0.4: Mingus Three was recorded in 1957.
  Fact 0.5: Mingus Three was first released on the Jubilee label.
Sentence 1: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 1.0: Tucson is a city.
  Fact 1.1: Tucson is the county seat of Pima County, Arizona, United States.
  Fact 1.2: Tucson is home to the University of Arizona.
  Fact 1.3: The 2010 United States Census put the population of Tucson at 520,116.
  Fact 1.4: The 2013 estimated population of the Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 1.5: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 1.6: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 1.7: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 1.8: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 1.9: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 1.10: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 1.11: Tucson is the 33rd largest city in the United States.
  Fact 1.12: Tucson is the 59th largest metropolitan area in the United States.
  Fact 1.13: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 1.14: The Tucson optics companies earn Tucson the nickname Optics Valley.
Sentence 2: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 2.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 2.1: The revived race was held on Saturday night under the lights.
  Fact 2.2: Phoenix is long considered a popular Indy car track.
  Fact 2.3: Phoenix has a rich history of open wheel races.
  Fact 2.4: Phoenix open wheel races include a spectacular crash involving Johnny Rutherford in 1980.
  Fact 2.5: Phoenix open wheel races include the final career victory for Indy legend Mario Andretti in 1993.
Sentence 3: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 3.0: Charles Mingus was born in Nogales, Arizona.
  Fact 3.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 3.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 3.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 3.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 3.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 3.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 3.7: Charles Mingus's ancestors included German American, African American, and Native American people.

Retrieved items:
<item 1>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 1>

<item 2>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 2>

<item 3>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 3>

<item 4>
São Paulo Gay Pride Parade
São Paulo LGBTQ Pride Parade () is an annual gay pride parade that has taken place in Avenida Paulista, in the city of São Paulo, Brazil, since 1997. It is
South America’s largest Pride parade, and is listed by Guinness World Records as the biggest pride parade in the world starting in 2006 with 2.5 million people.
They broke the Guinness record in 2009 with four million attendees. They have kept the title from 2006 to at least 2016. They had five million attendants in
2017. As of 2019 it has three to five million each year. In 2010, the city hall of São Paulo invested 1 million reais in the parade. The event is the second
largest of the city, after only Formula One. According to the LGBT app Grindr, the gay parade of the city was elected the best in the world.
</item 4>

<item 5>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 5>

<item 6>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 6>

<item 7>
San Miguel de Allende
San Miguel de Allende (Spanish pronunciation: (san mi'ɣel de a'ʎende)) is a city and municipality located in the far eastern part of the state of Guanajuato in
central Mexico. It is part of the macroregion of Bajío. It is 274 km (170 mi) from Mexico City, 86 km (53 mi) from Queretaro, and 97 km (60 mi) from the state
capital of Guanajuato. Historically, the town is important as being the birthplace of Mexican General Ignacio Allende, whose surname was added to the town's
name in 1826, as well as the first municipality declared independent of Spanish rule by the nascent insurgent army during the Mexican War of Independence. San
Miguel de Allende was also a critical epicenter during the historic Chichimeca War (1540 - 1590) where the Chichimeca Confederation defeated the Spanish Empire
in the initial colonization war. Today, the town is a proclaimed World Heritage Site, attracting thousands of tourists and new residents from abroad every year.
</item 7>

<item 8>
1963 Mexican Grand Prix
Jim Clark dominated the race from pole position, a time that was 1.7 seconds faster than anybody else. Mexico was considered one of his most successful venues.
His fastest lap of the race eclipsed his pole time by 0.7 seconds, and he lapped the entire field except for second and third behind him. He would eventually
score a total of five pole positions, four fastest laps and three victories at the venue in his Formula One career. This was also his sixth win, his sixth
fastest lap, and his sixth pole position of the nine races completed in 1963.
</item 8>

<item 9>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 9>

<item 10>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 10>

<item 11>
The Black Saint and the Sinner Lady
The Black Saint and the Sinner Lady is a studio album by American jazz musician Charles Mingus, released on Impulse! Records in 1963. The album consists of a
single continuous composition—partially written as a ballet—divided into four tracks and six movements.
</item 11>

<item 12>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 12>

<item 13>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 13>

<item 14>
Indian River (New Hampshire)
The Indian River is a long river located in western New Hampshire in the United States. The river is a tributary of the Mascoma River, which in turn flows to
the Connecticut River and ultimately Long Island Sound.
</item 14>

<item 15>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 15>

<item 16>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 16>

<item 17>
Pithecanthropus Erectus (album)
Pithecanthropus Erectus is a 1956 album by jazz composer and bassist Charles Mingus. Mingus noted that this was the first album where he taught arrangements to
his musicians by ear in lieu of putting the chords and arrangements in writing.
</item 17>

<item 18>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 18>

<item 19>
Live from Austin, TX (Eric Johnson album)
Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City
Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of
Jimi Hendrix covers.
</item 19>

<item 20>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 20>

<item 21>
Seeds from the Underground
Seeds from the Underground is a studio album by Kenny Garrett. It was released on April 10, 2012, on Mack Avenue Records and received two Grammy nominations in
Best Jazz Instrumental Album and Best Improvised Jazz Solo categories, as well as a NAACP Image Award nomination in Outstanding Jazz Album category, a Soul
Train Award nomination in Best Traditional Jazz Artist/Group category, a Jazz Awards nomination for Alto Saxophonist of the Year and an Echo Award win in the
Saxophonist of the Year category.
</item 21>

<item 22>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 22>

<item 23>
Something Like a Bird
Something Like a Bird is an album by Charles Mingus, released on the Atlantic label in 1981. The album reached a peak position of number 37 on the "Billboard"
Jazz Albums chart. Mingus is featured as composer and director but does not actually play on this album as his ALS had progressed to the point where he was no
longer able to do so. These were the last sessions of his own music he ever participated in, although he did attend one session for the partial collaboration
with Joni Mitchell, Mingus before his death in January 1979.
</item 23>

<item 24>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 24>

<item 25>
Richard J. Carling
Richard J. Carling (born December 6, 1937), was an American politician who was a Republican member of the Utah House of Representatives and Utah State Senate.
An attorney, he attended the University of Utah where he earned a law degree. He is an avid runner and has run in over 155 races, including over 35 Honolulu
Marathons and 38 consecutive Boston Marathons.
</item 25>

<item 26>
2008 Japanese motorcycle Grand Prix
The 2008 Japanese motorcycle Grand Prix was the fifteenth round of the 2008 MotoGP Championship. It took place on the weekend of 26–28 September 2008 at the
Twin Ring Motegi, located in Motegi, Japan.
</item 26>

<item 27>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 27>

<item 28>
Mingus Plays Piano
Mingus Plays Piano is a 1963 solo jazz album by Charles Mingus. The album is notable for Mingus's departure from his usual role as composer and double-bassist
in ensemble recordings, instead playing piano without any additional musicians.
</item 28>

<item 29>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 29>

<item 30>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 30>

<item 31>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 31>

<item 32>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 32>

<item 33>
The Jazz Experiments of Charlie Mingus
The Jazz Experiments of Charlie Mingus is an album by jazz bassist and composer Charles Mingus released on the Bethlehem label. The album is a compilation of
tracks originally released by Period Records as two 10-inch LP's entitled Jazzical Moods and co-credited to John LaPorta.
</item 33>

<item 34>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 34>

<item 35>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 35>

<item 36>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 36>

<item 37>
Chicago Cubs
In 1935 the Cubs claimed the pennant in thrilling fashion, winning a record 21 games in a row in September. The '38 club saw Dizzy Dean lead the team's pitching
staff and provided a historic moment when they won a crucial late-season game at Wrigley Field over the Pittsburgh Pirates with a walk-off home run by Gabby
Hartnett, which became known in baseball lore as "The Homer in the Gloamin'".
</item 37>

<item 38>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 38>

<item 39>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 39>

<item 40>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 40>

<item 41>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 41>

<item 42>
Mitzi Meyerson
She was born into a musical family in Chicago, Illinois, where she began her concert career at the age of seven. After completing her university and graduate
studies in Chicago and Oberlin, Ohio, she moved to London to co-found the ensemble Trio Sonnerie (with Monica Huggett and Sarah Cunningham), with whom she
performed and recorded extensively.
</item 42>

<item 43>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 43>

<item 44>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 44>

<item 45>
Sco-Mule
Sco-Mule is a live album by the American rock band Gov't Mule featuring jazz guitarist John Scofield, recorded at two 1999 shows in Atlanta, Georgia, with the
band's original members Warren Haynes, Allen Woody, and Matt Abts.
</item 45>

<item 46>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 46>

<item 47>
Tijuana Moods
Tijuana Moods is an album by Charles Mingus originally recorded in 1957 but not released until June 1962. It was reissued in 1986 on CD as "New Tijuana Moods"
with four alternate takes. 2-CD expanded versions with further alternate takes were issued by RCA in 2000 and by Columbia in 2010.
</item 47>

<item 48>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 48>

<item 49>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 49>

<item 50>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 50>

<item 51>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 51>

<item 52>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 52>

<item 53>
Chicago Cubs
The 1989 film Back to the Future Part II depicts the Chicago Cubs defeating a baseball team from Miami in the 2015 World Series, ending the longest championship
drought in all four of the major North American professional sports leagues. In 2015, the Miami Marlins failed to make the playoffs and were able to make it to
the 2015 National League Wild Card round and move on to the 2015 National League Championship Series by October 21, 2015, the date where protagonist Marty McFly
traveled to the future in the film. However, it was on October 21 that the Cubs were swept by the New York Mets in the NLCS.
</item 53>

<item 54>
Detroit
Over a 60-year period, white flight occurred in the city. According to an estimate of the Michigan Metropolitan Information Center, from 2008 to 2009 the
percentage of non-Hispanic White residents increased from 8.4% to 13.3%. Some empty nesters and many younger White people moved into the city while many African
Americans moved to the suburbs.
</item 54>

<item 55>
Carnival Road March
In Trinidad and Tobago the Road March title has been given out in every year since 1932 (with the exception of years affected by World War II when Carnival did
not take place). Scoring is based upon a rank - and - points system devised by a Carnival committee before the start of the parade. The Road March title is
among the most prestigious in Trinidad Carnival. The most such titles have gone to the Mighty Sparrow and Machel Montano with eight wins, Super Blue, with nine
wins, and the late Lord Kitchener, with ten. In the mid-1970s, women entered the calypso men 's oriented arena. Calypso Rose was the first female to win the
Trinidad Road March competition in 1977 with her song ``Gimme More Tempo ''. The following year with`` Come Leh We Jam'' she won the ``Calypso King
''competition, the first time a woman had received the award. The competition's title was changed to Calypso Monarch in her honour.
</item 55>

<item 56>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 56>

<item 57>
In the Heat of the Night (TV series)
The theme song, ``In the Heat of the Night, ''was recorded by Quincy Jones, and is usually paired with`` They Call Me Mr. Tibbs'' on albums. Bill Champlin of
the band Chicago sang the opening theme song for the television series.
</item 57>

<item 58>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 58>

<item 59>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 59>

<item 60>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 60>

<item 61>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 61>

<item 62>
Bob Franceschini
Bob Franceschini (born 1961) is an American jazz saxophonist, songwriter, and arranger. He also plays clarinet and ethnic flutes. He has appeared on more than
eighty albums of other recording artists, including those of Mike Stern, Paul Simon, and Willie Colón. He, Bob Reynolds and Bob Hemenger have hosted two
saxophone retreats in Nashville called the Inside Outside Saxophone Retreat.
</item 62>

<item 63>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 63>

<item 64>
Changes Two
Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted
in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
</item 64>

<item 65>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 65>

<item 66>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 66>

<item 67>
2002 Brazilian Grand Prix
The 2002 Brazilian Grand Prix (formally the XXXI Grande Prêmio Marlboro do Brasil) was a Formula One motor race held on 31 March 2002 at the Autódromo José
Carlos Pace, São Paulo, Brazil. It was the third round of the 2002 Formula One season and the thirty-first Brazilian Grand Prix. The 71-lap race was won by
Ferrari driver Michael Schumacher after starting from the second position. Ralf Schumacher finished second for the Williams team with David Coulthard third in a
McLaren.
</item 67>

<item 68>
Jalanan
Jalanan (“Streetside” in Bahasa Indonesia) is an award-winning 2013 feature-length Indonesian documentary film directed and produced by Daniel Ziv and featuring
Jakarta street musicians Bambang "Ho" Mulyono, Titi Juwariyah and Boni Putera. The movie follows the three musicians as they perform songs on Jakarta's commuter
buses, clash with the law and confront the tumultuous politics of modern-day Indonesia. It follows them back to their home villages in East Java and traces
their quest for legitimacy, identity and love in their adopted city of Jakarta.
</item 68>

<item 69>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 69>

<item 70>
Montevideo
In Montevideo, as throughout the Rio de Plata region, the most popular forms of music are tango, milonga and vals criollo. Many notable songs originated in
Montevideo including "El Tango supremo", La Cumparsita", La Milonga", "La Puñalada" and "Desde el Alma", composed by notable Montevideo musicians such as
Gerardo Matos Rodríguez, Pintín Castellanos and Rosita Melo. Tango is deeply ingrained in the cultural life of the city and is the theme for many of the bars
and restaurants in the city. Fun Fun' Bar, established in 1935, is one of the most important places for tango in Uruguay as is El Farolito, located in the old
part of the city and Joventango, Café Las Musas, Garufa and Vieja Viola. The city is also home to the Montevideo Jazz Festival and has the Bancaria Jazz Club
bar catering for jazz enthusiasts.
</item 70>

<item 71>
The Race Race
The Race Race was a 2008 radio show on Australia-wide radio station Triple J by Australian comedian team The Chaser. It was hosted by Chaser members Craig
Reucassel and Chris Taylor, with guest appearances from fellow Chaser member Chas Licciardello. The show directly commented on the 2008 United States
presidential election.
</item 71>

<item 72>
Detroit
Detroit (/dᵻˈtrɔɪt/) is the most populous city in the U.S. state of Michigan, the fourth-largest city in the Midwest and the largest city on the United
States–Canada border. It is the seat of Wayne County, the most populous county in the state. Detroit's metropolitan area, known as Metro Detroit, is home to 5.3
million people, making it the fourteenth-most populous metropolitan area in the United States and the second-largest in the Midwestern United States (behind
Chicago). It is a major port on the Detroit River, a strait that connects the Great Lakes system to the Saint Lawrence Seaway. The City of Detroit anchors the
second-largest economic region in the Midwest, behind Chicago, and the thirteenth-largest in the United States.
</item 72>

<item 73>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 73>

<item 74>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 74>

<item 75>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 75>

<item 76>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 76>

<item 77>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 77>

<item 78>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 78>

<item 79>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 79>

<item 80>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 80>

<item 81>
The Jazz Skyline
The Jazz Skyline is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1956 and released on the Savoy label.
</item 81>

<item 82>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 82>

<item 83>
George Adams (musician)
George Rufus Adams (April 29, 1940 Covington, Georgia – November 14, 1992 New York City) was an American jazz musician who played tenor saxophone, flute and
bass clarinet. He is best known for his work with Charles Mingus, Gil Evans, Roy Haynes and in the quartet he co-led with pianist Don Pullen, featuring bassist
Cameron Brown and drummer Dannie Richmond. He was also known for his idiosyncratic singing.
</item 83>

<item 84>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 84>

<item 85>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 85>

<item 86>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 86>

<item 87>
Mingus Three
Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie
Richmond which was recorded in 1957 and first released on the Jubilee label.
</item 87>

<item 88>
Kingpin (Tinsley Ellis album)
Kingpin is a 2000 blues album by Tinsley Ellis. It was recorded at Ocean Way by David Z (also the producer) who also mixed at Javelina Recording Studio (both in
Nashville, Tennessee) for Supersonic Productions. It was mastered by George Marino at Sterling Sound New York. Tinsley wrote/co-wrote three of the songs.
</item 88>

<item 89>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 89>

<item 90>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 90>

<item 91>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 91>

<item 92>
East Coasting
East Coasting is an album by Charles Mingus, recorded and released in 1957. It was reissued on CD with bonus takes in 1993.
</item 92>

<item 93>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 93>

<item 94>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 94>

<item 95>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 95>

<item 96>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 96>

<item 97>
1968 FIBA Intercontinental Cup
The 1968 FIBA Intercontinental Cup was the 3rd edition of the FIBA Intercontinental Cup for men's basketball clubs. It took place at Palestra and Spectrum,
Philadelphia. From the FIBA European Champions Cup participated Real Madrid and Simmenthal Milano, from the South American Club Championship participated
Botafogo, and from the NABL participated the Akron Wingfoots.
</item 97>

<item 98>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 98>

<item 99>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 99>

<item 100>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 100>
=== END ITEM id=f9db8982f84c6e24 ===

=== ITEM id=8d2a74899f8a1678 ===
Gold sentences and facts:
Sentence 0: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1 million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
  Fact 0.0: Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845.
  Fact 0.1: Scene in the Northwest: Portrait of John Henry Lefroy sold at auction in 2002 for C$5.1 million.
  Fact 0.2: Scene in the Northwest: Portrait of John Henry Lefroy was the most expensive Canadian painting ever sold at that time.
  Fact 0.3: Media magnate Ken Thomson purchased Scene in the Northwest: Portrait of John Henry Lefroy.
  Fact 0.4: Ken Thomson donated Scene in the Northwest: Portrait of John Henry Lefroy to the Art Gallery of Ontario.
  Fact 0.5: Scene in the Northwest: Portrait of John Henry Lefroy depicts British explorer John Henry Lefroy.
  Fact 0.6: Scene in the Northwest: Portrait of John Henry Lefroy depicts Lefroy on his successful expedition to map the Magnetic North Pole.
Sentence 1: A largely self-educated artist, Paul Kane grew up in Toronto (then known as York) and trained himself by copying European masters on a "Grand Tour" study trip through Europe. He undertook two voyages through the Canadian northwest in 1845 and from 1846 to 1848. The first trip took him from Toronto to Sault Ste. Marie and back. Having secured the support of the Hudson's Bay Company, he set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort Vancouver and Fort Victoria.
  Fact 1.0: Paul Kane was a largely self-educated artist.
  Fact 1.1: Paul Kane grew up in Toronto, then known as York.
  Fact 1.2: Paul Kane trained himself by copying European masters on a "Grand Tour" study trip through Europe.
  Fact 1.3: Paul Kane undertook two voyages through the Canadian northwest, in 1845 and from 1846 to 1848.
  Fact 1.4: Paul Kane's first trip took him from Toronto to Sault Ste. Marie and back.
  Fact 1.5: Paul Kane secured the support of the Hudson's Bay Company.
  Fact 1.6: Paul Kane set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort Vancouver and Fort Victoria.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the Toronto Coach Terminal directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the Toronto Coach Terminal was leased out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The Toronto Coach Terminal lease was for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Art Deco style Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 2.9: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 1>

<item 2>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 2>

<item 3>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 3>

<item 4>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 4>

<item 5>
Steve Karrys
Stelio William Karrys (June 20, 1924 – July 12, 1997) was a Canadian football player who played for the Toronto Argonauts and Ottawa Rough Riders. He won the
Grey Cup with Toronto in 1945, 1946, and 1952. He also attended and played football at the University of Toronto. He worked in his family business, Karrys
Brothers Corp., a tobacco and convenience-distribution business started by his father. He died in 1997.
</item 5>

<item 6>
Dufferin Street bridges
The Dufferin Street bridges are two inter-connected vehicular bridges in Toronto, Ontario, Canada. The bridges carry Dufferin Street over a railway corridor and
the Gardiner Expressway to Exhibition Place. The bridges closed to vehicular traffic in 2013. Temporary structures, namely Bailey bridges over the railway
tracks, will be built in 2013-2014 to allow a resumption of traffic in early 2014. Beginning in 2016 the bridges will be completely rebuilt to allow more tracks
to cross underneath and create a single span to the CNE grounds. As of March 2019 the spans over the Gardiner Expressway remain in place and the bailey bridges
replacing the older outer pedestrian bridges of the northern span with the inner vehicular steel plate box girder bridge still in place.
</item 6>

<item 7>
Paul Kane
A largely self-educated artist, Paul Kane grew up in Toronto (then known as York) and trained himself by copying European masters on a "Grand Tour" study trip
through Europe. He undertook two voyages through the Canadian northwest in 1845 and from 1846 to 1848. The first trip took him from Toronto to Sault Ste. Marie
and back. Having secured the support of the Hudson's Bay Company, he set out on a second, much longer voyage from Toronto across the Rocky Mountains to Fort
Vancouver and Fort Victoria.
</item 7>

<item 8>
Kipling GO Station
Kipling GO Station is a GO Transit railway station along the Milton line rail corridor in the Greater Toronto Area, Ontario, Canada. It is located at 27 St.
Albans Road in the Islington-City Centre West neighbourhood of Toronto (formerly Etobicoke), near Dundas Street. It is connected to the TTC's Kipling station on
the Bloor-Danforth subway line which is right underneath it.
</item 8>

<item 9>
Bryan Payton
Bryan Payton (born August 2, 1986 in West Covina, California) is a professional Canadian football linebacker most recently for the Toronto Argonauts of the
Canadian Football League. He signed as a free agent with the Argonauts on May 16, 2012. Payton was a member of the 100th Grey Cup winning team. He also played
college football for the Oregon State Beavers.
</item 9>

<item 10>
Scene in the Northwest: Portrait of John Henry Lefroy
Scene in the Northwest: Portrait of John Henry Lefroy, also known as The Surveyor, is a painting by Paul Kane circa 1845. It sold at auction in 2002 for C$5.1
million, making it the most expensive Canadian painting ever sold at that time. It was purchased by media magnate Ken Thomson, who donated it to the Art Gallery
of Ontario. The painting depicts British explorer John Henry Lefroy on his successful expedition to map the Magnetic North Pole.
</item 10>
=== END ITEM id=8d2a74899f8a1678 ===
