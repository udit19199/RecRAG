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

=== ITEM id=01f4ca15c6c74613 ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 0.1: Fort Hill is a National Historic Landmark.
  Fact 0.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.3: The Fort Hill house was the home of John C. Calhoun from 1825 to 1850.
  Fact 0.4: John C. Calhoun was a leading national politician of the period.
  Fact 0.5: The Fort Hill house is significant as the home of John C. Calhoun.
  Fact 0.6: The Fort Hill house is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean had withdrawn from the race two weeks earlier.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed suit a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most popular malls.
  Fact 2.0: North Point Mall is a shopping mall.
  Fact 2.1: North Point Mall is located in Alpharetta, Georgia.
  Fact 2.2: Alpharetta, Georgia is an affluent suburb of Atlanta.
  Fact 2.3: North Point Mall opened on October 20, 1993.
  Fact 2.4: North Point Mall opened as one of the largest shopping malls in the country.
  Fact 2.5: North Point Mall was the second final property built by Homart Development Company.
  Fact 2.6: As of 2018, North Point Mall is one of Atlanta's most popular malls.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: Clemson University is located in Clemson.
  Fact 3.1: University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students.
  Fact 3.3: University of South Carolina has 34,618 students.
  Fact 3.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 3.5: University of South Carolina's school colors are Garnet and Black.
  Fact 3.6: Clemson University's nickname is Tigers.
  Fact 3.7: University of South Carolina's nickname is Gamecocks.
  Fact 3.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 3.9: University of South Carolina's mascot is Cocky.
  Fact 3.10: Clemson University has 5 national championships.
  Fact 3.11: University of South Carolina has 10 national championships.

Retrieved items:
<item 1>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 1>

<item 2>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 2>

<item 3>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 3>

<item 4>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 4>

<item 5>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 5>

<item 6>
North Point Mall
North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest
shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most
popular malls.
</item 6>

<item 7>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 7>

<item 8>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 8>

<item 9>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 9>

<item 10>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 10>
=== END ITEM id=01f4ca15c6c74613 ===

=== ITEM id=108d71894c8d0400 ===
Gold sentences and facts:
Sentence 0: Julie Dawn Cole (born 26 October 1957) is an English actress who has been active for some 40 years. She began as a child performer in what remains her best - remembered film, 1971's Willy Wonka & the Chocolate Factory, playing the spoiled Veruca Salt. She has two children.
  Fact 0.0: Julie Dawn Cole (born 26 October 1957) is an English actress.
  Fact 0.1: Julie Dawn Cole has been active for some 40 years.
  Fact 0.2: Julie Dawn Cole began as a child performer in her best-remembered film, 1971's Willy Wonka & the Chocolate Factory.
  Fact 0.3: In Willy Wonka & the Chocolate Factory, Julie Dawn Cole played the spoiled Veruca Salt.
  Fact 0.4: Julie Dawn Cole has two children.
Sentence 1: Veruca Salt is a greedy, demanding, manipulative and stingy brat. She demands every single thing she wants (and more), the second person to find a Golden Ticket, the third eliminated from the tour. A selfish, rotten brat who shows her wealthy family no mercy and has absolutely no regard for other people's property, Veruca frequently pesters her parents to purchase a variety of different objects for her. In the 2005 film, it is revealed that she owns a pony, two dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster, totalling up to 21 pets. But when she interferes with the trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars, she is judged as a ``bad nut ''by the squirrels and discarded into the adjacent 'garbage chute' and her parents follow. All three are later seen leaving the factory`` covered in garbage''. Her nationality was never specified in Dahl's novel, but she hails from an upper - class family in the United Kingdom in both films.
  Fact 1.0: Veruca Salt is a greedy, demanding, manipulative and stingy brat.
  Fact 1.1: Veruca Salt demands every single thing she wants, and more.
  Fact 1.2: Veruca Salt demands the second person to find a Golden Ticket.
  Fact 1.3: Veruca Salt demands the third person to be eliminated from the tour.
  Fact 1.4: Veruca Salt is a selfish, rotten brat who shows her wealthy family no mercy.
  Fact 1.5: Veruca Salt has no regard for other people's property.
  Fact 1.6: Veruca Salt frequently pesters her parents to purchase a variety of different objects for her.
  Fact 1.7: In the 2005 film, Veruca Salt is revealed to own a pony, two dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster.
  Fact 1.8: In the 2005 film, Veruca Salt's pets total 21.
  Fact 1.9: Veruca Salt interferes with the trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars.
  Fact 1.10: The squirrels judge Veruca Salt as a 'bad nut' and discard her into the adjacent 'garbage chute'.
  Fact 1.11: Veruca Salt's parents follow her into the garbage chute.
  Fact 1.12: All three (Veruca Salt and her parents) are later seen leaving the factory 'covered in garbage'.
  Fact 1.13: Veruca Salt's nationality was never specified in Dahl's novel.
  Fact 1.14: Veruca Salt hails from an upper-class family in the United Kingdom in both films.

Retrieved items:
<item 1>
List of Charlie and the Chocolate Factory characters
Violet Beauregarde Charlie and the Chocolate Factory character First appearance Charlie and the Chocolate Factory Created by Roald Dahl Portrayed by Denise
Nickerson (1971) AnnaSophia Robb (2005) Voiced by AnnaSophia Robb (2005 video game) Dallas Lovato (Tom and Jerry: Willy Wonka and the Chocolate Factory)
Information Gender Female Family Ginger Beauregarde (mother) Sam Beauregarde (father) Nationality American
</item 1>

<item 2>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
</item 2>

<item 3>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and is along with four other contest winners, subsequently led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 3>

<item 4>
List of Charlie and the Chocolate Factory characters
The character was played by David Kelly in the 2005 film adaptation, Charlie and the Chocolate Factory. Veteran actor Gregory Peck was originally selected to
play the role, but he died in 2003 before filming began. This version of the character is written as more calm than the 1971 version. An original backstory to
Grandpa Joe's past was added to Tim Burton's film, wherein it is said that Joe worked for Wonka until the latter fired all his workers from his factory due to
constant corporate espionage by rival confectionery manufacturers. When he returns to the factory with Charlie for the tour, Wonka asks if he was a spy working
for a competing factory before he humbly welcomes him back.
</item 4>

<item 5>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory is a 1971 American musical fantasy family film directed by Mel Stuart, and starring Gene Wilder as Willy Wonka. It is an
adaptation of the 1964 novel Charlie and the Chocolate Factory by Roald Dahl. Dahl was credited with writing the film's screenplay; however, David Seltzer, who
went uncredited in the film, was brought in to re-work the screenplay against Dahl's wishes, making major changes to the ending and adding musical numbers.
These changes and other decisions made by the director led Dahl to disown the film.
</item 5>

<item 6>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and, along with four other contest winners, is led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 6>

<item 7>
List of Charlie and the Chocolate Factory characters
Veruca Salt is a greedy, demanding, manipulative and stingy brat. She demands every single thing she wants (and more), the second person to find a Golden
Ticket, the third eliminated from the tour. A selfish, rotten brat who shows her wealthy family no mercy and has absolutely no regard for other people's
property, Veruca frequently pesters her parents to purchase a variety of different objects for her. In the 2005 film, it is revealed that she owns a pony, two
dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster, totalling up to 21 pets. But when she interferes with the
trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars, she is judged as a ``bad nut ''by the squirrels and discarded into
the adjacent 'garbage chute' and her parents follow. All three are later seen leaving the factory`` covered in garbage''. Her nationality was never specified in
Dahl's novel, but she hails from an upper - class family in the United Kingdom in both films.
</item 7>

<item 8>
Charlie and the Chocolate Factory
One day, Charlie sees a fifty - pence coin (dollar bill in the US version) buried in the snow. He then buys himself a Wonka Bar and finds the fifth golden
ticket and shows it to his parents. The ticket says he can bring any family members with him to the factory and Charlie's parents decide to allow Grandpa Joe to
go with him.
</item 8>

<item 9>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory Theatrical release poster Directed by Tim Burton Produced by Brad Grey Richard D. Zanuck Screenplay by John August Based on
Charlie and the Chocolate Factory by Roald Dahl Starring Johnny Depp Freddie Highmore David Kelly Helena Bonham Carter Noah Taylor Missi Pyle James Fox Deep Roy
Christopher Lee Narrated by Geoffrey Holder Music by Danny Elfman Cinematography Philippe Rousselot Edited by Chris Lebenzon Production companies The Zanuck
Company Plan B Entertainment Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date July 10, 2005 (2005 - 07 - 10) (Grauman's Chinese
Theatre) July 15, 2005 (2005 - 07 - 15) (United States) July 29, 2005 (2005 - 07 - 29) (United Kingdom) Running time 115 minutes Country United States United
Kingdom Language English Budget $150 million Box office $475 million
</item 9>

<item 10>
List of Charlie and the Chocolate Factory characters
Charlie Bucket is a title character and the protagonist of Charlie and the Chocolate Factory, its sequel Charlie and the Great Glass Elevator, and the film
adaptations of these books. He is depicted as a kind - hearted, nice, selfless, sweet, brave, but poor boy that lives with his mother, father and four bedridden
grandparents. Charlie was to have been a little black boy at the outset, but the detail was changed at the insistence of Dahl's literary agent to better appeal
to audiences. In 1971, he has a newspaper route after school. He and his family follow the progress of the hunt for the Golden Tickets in newspapers, in films,
and on television. Unlike the first four finalists, Charlie is honest and generous. In the 1971 film, Charlie was portrayed by Peter Ostrum, in his only film
appearance. His nationality is never explicitly stated, but in the 1971 film, he speaks with an American accent, and in the 2005 film, he speaks with an English
accent. The filmmakers have stated that it was their intention that Charlie's hometown be kept ambiguous.
</item 10>
=== END ITEM id=108d71894c8d0400 ===

=== ITEM id=6289eae74972c1a3 ===
Gold sentences and facts:
Sentence 0: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 0.0: The Definitive Collection is a 1997 greatest hits compilation album
  Fact 0.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen
  Fact 0.2: The Definitive Collection features five hits by the Raspberries, a power pop group Eric Carmen led in the early 1970s
  Fact 0.3: The Definitive Collection contains Eric Carmen's versions of two major hits he wrote for Shaun Cassidy
  Fact 0.4: The Definitive Collection contains two popular songs from the movie Dirty Dancing
  Fact 0.5: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'
Sentence 1: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 1.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States
  Fact 1.1: The population of Cleveland, North Carolina was 871 at the 2010 census
Sentence 2: ``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987). The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top 100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
  Fact 2.0: 'Hungry Eyes' is a song performed by American artist Eric Carmen
  Fact 2.1: Eric Carmen is a former member of the band Raspberries
  Fact 2.2: 'Hungry Eyes' was featured in the film Dirty Dancing (1987)
  Fact 2.3: 'Hungry Eyes' was recorded at Beachwood Studios in Beachwood, Ohio in 1987
  Fact 2.4: 'Hungry Eyes' peaked at number 4 on the Billboard Hot 100 chart
  Fact 2.5: 'Hungry Eyes' peaked at number 3 on the Cash Box Top 100 in 1988
  Fact 2.6: 'Hungry Eyes' is a power ballad
  Fact 2.7: 'Hungry Eyes' was not released commercially in the UK
  Fact 2.8: 'Hungry Eyes' peaked at number 82 in the UK in January 1988
  Fact 2.9: 'Hungry Eyes' charted in the UK purely on import sales
Sentence 3: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 3.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina
  Fact 3.1: Gold Hill is near the Cabarrus County line
  Fact 3.2: Gold Hill is situated near the Yadkin River
  Fact 3.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road
  Fact 3.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century

Retrieved items:
<item 1>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 1>

<item 2>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 2>

<item 3>
Forrest Gump
In 1951 in Greenbow, Alabama, young Forrest is fitted with leg braces to correct a curved spine, and is not able to walk. He lives alone with his mother, who
runs a boarding house out of their home that attracts many tenants, including a young Elvis Presley, who plays the guitar for Forrest and incorporates his jerky
dance movements into his famous performances. On the first day in school, Forrest meets a girl  called Jenny Curran, and the two become good friends.
</item 3>

<item 4>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 4>

<item 5>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 5>

<item 6>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 6>

<item 7>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 7>

<item 8>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 8>

<item 9>
Baby Driver
Fleeing Atlanta, Baby and Debora run into a police roadblock. Debora prepares to ram it, but Baby stops her and surrenders, telling her she does not belong in
the world of crime. At Baby's trial, Joseph, Debora, and several people Baby saved during the robberies testify in his defense. Baby is sentenced to 25 years in
prison with a parole hearing after five years. He receives postcards from Debora, who promises to wait for him. Baby is released and finds Debora waiting, and
they kiss.
</item 9>

<item 10>
Kis-Küküllő County
Kis-Küküllő was an administrative county (comitatus) of the Kingdom of Hungary. Its territory is now in central Romania (central Transylvania). Kis-Küküllő is
the Hungarian name for the Târnava Mică River. The capital of the county was "Dicsőszentmárton" (now Târnăveni).
</item 10>

<item 11>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 11>

<item 12>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 12>

<item 13>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 13>

<item 14>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 14>

<item 15>
Grease (film)
In the summer of 1958, greaser Danny Zuko and sweet Australian girl Sandy Olsson meet at the beach and fall in love. When the summer comes to an end, Sandy,
whose family is returning to Australia, worries that they might never meet again, but Danny tells her that their love is ``only the beginning. ''At the
beginning of the new school year at Rydell High School (`` Grease''), Danny reunites with his fellow gang members, the T - Birds, of whom his best friend
Kenickie, along with Doody, Sonny, and Putzie are members. Meanwhile, unbeknownst to Danny, Sandy arrives at school, with her family's plans having changed,
with her new friend Frenchy, a member of the Pink Ladies. Other Pink Ladies Rizzo, Marty, and Jan also arrive, excited to be seniors, as does Patty Simcox, a
high - achieving cheerleader.
</item 15>

<item 16>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 16>

<item 17>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 17>

<item 18>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 18>

<item 19>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 19>

<item 20>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 20>
=== END ITEM id=6289eae74972c1a3 ===

=== ITEM id=3abc4bd69f3f3586 ===
Gold sentences and facts:
Sentence 0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 0.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 0.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 0.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 0.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 0.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 0.5: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 0.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 0.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 0.8: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 0.9: The Saudi government estimates the country at 2,217,949 square kilometres.
  Fact 0.10: Other reputable estimates of Saudi Arabia's size vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 0.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 0.12: In the early 1990s, population distribution in Saudi Arabia varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Abdulaziz's wars of conquest resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 2.1: Israel is called יִשְׂרָאֵל in Hebrew and إِسْرَائِيل in Arabic.
  Fact 2.2: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 2.3: Israel has a land border with Lebanon to the north.
  Fact 2.4: Israel has a land border with Syria to the northeast.
  Fact 2.5: Israel has a land border with Jordan on the east.
  Fact 2.6: Israel borders the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.7: Israel borders Egypt to the southwest.
  Fact 2.8: Israel contains geographically diverse features within its relatively small area.
  Fact 2.9: Israel's economy and technology center is Tel Aviv.
  Fact 2.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.12: Israel's population was estimated in 2017 to be 8,777,580 people.
  Fact 2.13: In 2017, 74.7% of Israel's population was Jewish, 20.8% Arab and 4.5% others.
Sentence 3: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 3.0: Shiraz is the economic center of southern Iran.
  Fact 3.1: The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz.
  Fact 3.2: The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India.
  Fact 3.3: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 3.4: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 3.5: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 3.6: Iranian long-distance merchants from Fars established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 3.7: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 3.8: Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate in Shiraz.
  Fact 3.9: Shiraz has a major oil refinery.
  Fact 3.10: Shiraz is a major center for Iran's electronic industries.
  Fact 3.11: 53% of Iran's electronic investment has been centered in Shiraz.

Retrieved items:
<item 1>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 1>

<item 2>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 2>

<item 3>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 3>

<item 4>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 4>

<item 5>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 5>

<item 6>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 6>

<item 7>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 7>

<item 8>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 8>

<item 9>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 9>

<item 10>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 10>
=== END ITEM id=3abc4bd69f3f3586 ===

=== ITEM id=c2bfde3788e6ac69 ===
Gold sentences and facts:
Sentence 0: Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa, but he insists that he is.
  Fact 0.0: Attorney Fred Gailey, played by John Payne, is Doris's neighbor.
  Fact 0.1: Fred Gailey takes Susan to see Santa.
  Fact 0.2: Susan is the daughter of a young divorcée.
  Fact 0.3: Susan is played by Natalie Wood.
  Fact 0.4: Doris has raised Susan to not believe in fairy tales.
  Fact 0.5: Susan is shaken after seeing Kris speak Dutch with a girl who does not know English.
  Fact 0.6: Doris asks Kringle to tell Susan that he is not Santa.
  Fact 0.7: Kringle insists that he is Santa.
Sentence 1: The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman, with an early screen appearance from Lana Wood, the sister of Natalie Wood.
  Fact 1.0: The film stars Rosalind Russell.
  Fact 1.1: The film stars Jack Hawkins.
  Fact 1.2: The film stars Richard Beymer.
  Fact 1.3: The film stars Maximilian Schell.
  Fact 1.4: The film stars Annette Gorman.
  Fact 1.5: The film has an early screen appearance from Lana Wood.
  Fact 1.6: Lana Wood is the sister of Natalie Wood.

Retrieved items:
<item 1>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 1>

<item 2>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 2>

<item 3>
Five Finger Exercise
The film stars Rosalind Russell, Jack Hawkins, Richard Beymer, Maximilian Schell, and Annette Gorman, with an early screen appearance from Lana Wood, the sister
of Natalie Wood.
</item 3>

<item 4>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 4>

<item 5>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 5>

<item 6>
Miracle on 34th Street
Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe
in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa,
but he insists that he is.
</item 6>

<item 7>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 7>

<item 8>
Miracle on 34th Street
Miracle on 34th Street (originally released in the United Kingdom as The Big Heart) is a 1947 American Christmas comedy - drama film written and directed by
George Seaton and based on a story by Valentine Davies. It stars Maureen O'Hara, John Payne, Natalie Wood and Edmund Gwenn. The story takes place between
Thanksgiving Day and Christmas Day in New York City, and focuses on the impact of a department store Santa Claus who claims to be the real Santa. The film has
become a perennial Christmas favorite.
</item 8>

<item 9>
Miracle on 34th Street
Kris Kringle (Edmund Gwenn) is indignant to find that the man assigned to play Santa in the annual Macy's Thanksgiving Day Parade (Percy Helton) is intoxicated.
When he complains to event director Doris Walker (Maureen O'Hara), she persuades Kris to take his place. He does so well, he is hired to play Santa at Macy's
flagship New York City store on 34th Street.
</item 9>

<item 10>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 10>
=== END ITEM id=c2bfde3788e6ac69 ===
