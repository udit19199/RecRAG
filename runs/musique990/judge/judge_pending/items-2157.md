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

This file has 3 items.

=== ITEM id=dffd49c82a94100f ===
Gold sentences and facts:
Sentence 0: 2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
  Fact 0.0: 2030: The Real Story of What Happens to America is a novel.
  Fact 0.1: 2030: The Real Story of What Happens to America is the first novel by Albert Brooks.
  Fact 0.2: Albert Brooks is an American actor.
  Fact 0.3: Albert Brooks is an American comedian.
Sentence 1: Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger (Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
  Fact 1.0: Albert Brooks acted in other writers' and directors' films during the 1980s and 1990s.
  Fact 1.1: Albert Brooks had a cameo in the opening scene of a film.
  Fact 1.2: In his cameo Albert Brooks played a driver whose passenger, Dan Aykroyd, has a shocking secret.
  Fact 1.3: Broadcast News is a hit film directed by James L. Brooks.
  Fact 1.4: Broadcast News was released in 1987.
  Fact 1.5: Albert Brooks was nominated for an Academy Award for Best Supporting Actor for Broadcast News.
  Fact 1.6: In Broadcast News Albert Brooks played an insecure, supremely ethical network TV reporter.
  Fact 1.7: In Broadcast News Albert Brooks's character asks the rhetorical question, 'Wouldn't this be a great world if insecurity and desperation made us more attractive?'
  Fact 1.8: Albert Brooks won positive notices for his role in 1998's Out of Sight.
  Fact 1.9: In Out of Sight Albert Brooks played an untrustworthy banker and ex-convict.

Retrieved items:
<item 1>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 1>

<item 2>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 2>

<item 3>
List of black Primetime Emmy Award winners and nominees
1997 CCH Pounder ER Nominated Della Reese Touched by an Angel Nominated Gloria Reuben ER Nominated 1998 Della Reese Touched by an Angel Nominated Gloria Reuben
ER Nominated 2005 CCH Pounder The Shield Nominated 2006 Chandra Wilson Grey's Anatomy Nominated 2007 Nominated 2008 Nominated 2009 Nominated 2015 Uzo Aduba
Orange Is the New Black Won Fifth black actress to win in this category. With this win, she becomes first actress to win for same role in both Comedy and Drama
categories. 2017 Nominated Thandie Newton Westworld Nominated Samira Wiley The Handmaid's Tale Nominated
</item 3>

<item 4>
When Harry Met Sally...
Columbia Pictures released When Harry Met Sally... in select cities, letting word of mouth generate interest, before gradually expanding distribution. The film
grossed $92.8 million in North America. Ephron received a British Academy Film Award, an Oscar nomination, and a Writers Guild of America Award nomination for
her screenplay. The film is ranked 23rd on AFI's 100 Years... 100 Laughs list of the top comedy films in American cinema and number 60 on Bravo's "100 Funniest
Movies". In early 2004, the film was adapted for the stage in a production starring Luke Perry and Alyson Hannigan.
</item 4>

<item 5>
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series Awarded for Outstanding Supporting Actor in a Drama Series Country United States
Presented by Academy of Television Arts & Sciences First awarded 1954 Currently held by John Lithgow, The Crown (2017) Website emmys.com
</item 5>

<item 6>
There Will Be Blood
There Will Be Blood is a 2007 American drama film written and directed by Paul Thomas Anderson. It stars Daniel Day - Lewis and Paul Dano. The film was inspired
by Upton Sinclair's novel Oil! It tells the story of a silver miner - turned - oilman (Day - Lewis) on a ruthless quest for wealth during Southern California's
oil boom of the late 19th and early 20th centuries. Kevin J. O'Connor, Ciarán Hinds, and Dillon Freasier are also featured in the film.
</item 6>

<item 7>
Mr. Smith Goes to Washington
The governor of an unnamed western state, Hubert ``Happy ''Hopper (Guy Kibbee), has to pick a replacement for recently deceased U.S. Senator Sam Foley. His
corrupt political boss, Jim Taylor (Edward Arnold), pressures Hopper to choose his handpicked stooge, while popular committees want a reformer, Henry Hill. The
governor's children want him to select Jefferson Smith (James Stewart), the head of the Boy Rangers. Unable to make up his mind between Taylor's stooge and the
reformer, Hopper decides to flip a coin. When it lands on edge -- and next to a newspaper story on one of Smith's accomplishments -- he chooses Smith,
calculating that his wholesome image will please the people while his naïveté will make him easy to manipulate.
</item 7>

<item 8>
The Faithful Spy
The Faithful Spy is a novel by "New York Times" reporter Alex Berenson. The novel won an Edgar award for Best First novel. It was published in 2006 by Random
House and deals with the September 11th terrorist attacks.
</item 8>

<item 9>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 9>

<item 10>
Separate Lies
Separate Lies is a 2005 British drama film directed by Julian Fellowes, who also wrote the screenplay, updating the 1951 novel "A Way Through the Wood" by Nigel
Balchin, which had already been turned into a stage play under the title "Waiting for Gillian" in 1957. The film stars Tom Wilkinson, Emily Watson and Rupert
Everett. "Separate Lies" marked the directorial debut of Julian Fellowes, who had worked mostly as an actor and won an Academy Award with his screenplay for
Robert Altman's "Gosford Park".
</item 10>

<item 11>
Underground Secrets
Underground Secrets () is a 1991 Swedish drama film directed by Clas Lindberg. Lindberg won the award for Best Screenplay and was nominated for Best Director at
the 27th Guldbagge Awards.
</item 11>

<item 12>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut. It was filmed in Beaufort, South Carolina.
</item 12>

<item 13>
70th Academy Awards
The winners were announced during the awards ceremony on March 23, 1998. With eleven awards, Titanic tied with Ben - Hur for the most academy awards in Oscar
history. It also became the first film to win Best Picture without a screenplay nomination since 1965's The Sound of Music. Best Actress winner Helen Hunt was
the first performer to win an Oscar while concurrently starring in a television series; Jack Nicholson became the fourth performer to win at least three acting
Oscars. Both won for their roles in As Good as it Gets, making it the seventh film to win both lead acting awards. Nominated for their performances as Rose
DeWitt Bukater in Titanic, Best Actress nominee Kate Winslet and Best Supporting Actress nominee Gloria Stuart became the first pair of actress nominated for
portraying the same character in the same film. At age 87, Stuart also became the oldest performer nominated for a competitive Oscar.
</item 13>

<item 14>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 14>

<item 15>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 15>

<item 16>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 16>

<item 17>
Lyle R. Wheeler
Lyle Reynolds Wheeler (February 2, 1905 – January 10, 1990) was an American motion picture art director. He received five Academy Awards — for "Gone with the
Wind" (1939), "Anna and the King of Siam" (1946), "The Robe" (1953), "The King and I" (1956) and "The Diary of Anne Frank" (1959).
</item 17>

<item 18>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 18>

<item 19>
Danny Huston
Daniel Sallis Huston (born May 14, 1962) is an American actor, writer, and director. Huston got his start directing Mr. North, starring Anthony Edwards, Robert
Mitchum, and Huston's half-sister, Anjelica Huston. Later, Huston gave his breakthrough acting performance in the independent film Ivans Xtc and was nominated
for Best Male Performance at the Independent Spirit Awards in 2003.
</item 19>

<item 20>
Duncan Tucker
Tucker was born in Arizona and graduated from New York University. After the short subject film "The Mountain King", which was screened at over 31 international
festivals, he wrote and directed his first feature film, "Transamerica". His book "Many Fish" is published by Ascent, and his photos and pictures are exhibited
at many New York art galleries.
</item 20>

<item 21>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 21>

<item 22>
9th Empire Awards
The 9th Empire Awards ceremony (officially known as the Sony Ericsson Empire Awards), presented by the British film magazine "Empire", honored the best films of
2003 and took place on 4 February 2004 at The Dorchester Hotel in London, England. During the ceremony, "Empire" presented Empire Awards in nine categories as
well as three honorary awards. The Lifetime Achievement Award was renamed to Career Achievement Award this year but was reverted to its former name at its next
and last presentation. The ceremony was televised live in the United Kingdom by Sky Movies 1 with highlights and exclusive backstage interviews airing on Sky
One Mix on 5 February. English actor Bill Bailey hosted the show for the first time. The awards were sponsored by Sony Ericsson for the second consecutive year.
</item 22>

<item 23>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 23>

<item 24>
The Lord of the Rings
In 1957, The Lord of the Rings was awarded the International Fantasy Award. Despite its numerous detractors, the publication of the Ace Books and Ballantine
paperbacks helped The Lord of the Rings become immensely popular in the United States in the 1960s. The book has remained so ever since, ranking as one of the
most popular works of fiction of the twentieth century, judged by both sales and reader surveys. In the 2003 ``Big Read ''survey conducted in Britain by the
BBC, The Lord of the Rings was found to be the`` Nation's best - loved book''. In similar 2004 polls both Germany and Australia also found The Lord of the Rings
to be their favourite book. In a 1999 poll of Amazon.com customers, The Lord of the Rings was judged to be their favourite ``book of the millennium ''. The Lord
of the Rings was awarded the Prometheus Hall of Fame Award in 2009.
</item 24>

<item 25>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 25>

<item 26>
Prizes (novel)
Prizes is a 1995 novel written by Erich Segal. It tells stories of three principal characters: Adam Coopersmith (a genius immunologist), Sandy Raven (a cell
biologist bitter from betrayal), and Isabel Da Costa (a child prodigy who goes on to win a Nobel Prize in Physics).
</item 26>

<item 27>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 27>

<item 28>
Beginners
"Beginners" premiered at the 2010 Toronto International Film Festival, where the "Los Angeles Times" heralded it as a "heady, heartfelt film" with a cast who
have "a strong sense of responsibility to their real-world counterparts". Christopher Plummer received numerous accolades, including the 2011 Academy Award for
Best Supporting Actor, for his performance.
</item 28>

<item 29>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 29>

<item 30>
Roy Kinnear
Roy Mitchell Kinnear (8 January 1934 -- 20 September 1988) was an English actor. He is known for his roles in films directed by Richard Lester; including
Algernon in Help! (1965); Clapper in How I Won the War (1967); and Planchet in The Three Musketeers (1973), reprising the latter role in the 1974 and 1989
sequels. He is also known for playing Henry Salt in the 1971 film Willy Wonka & the Chocolate Factory.
</item 30>

<item 31>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 31>

<item 32>
Meditations in an Emergency
In the season's first episode, ``For Those Who Think Young, ''the book is read by an unknown character in a bar and later by the show's main character, Don
Draper. At the conclusion of the episode, a passage from the fourth section of the poem`` Mayakovsky'' is read as Draper inscribes the book to a then - unknown
recipient with the message, ``Made me think of you - D '', and subsequently places the book in an envelope and drops it in the mailbox. In the season's 12th
episode,`` The Mountain King'', Draper, visiting California on business, visits Anna Draper and finds the book he sent on her bookshelf -- revealing that she
was the previously unknown recipient. Episode 13, ``Meditations in an Emergency '', is set at the time of the Cuban Missile Crisis and takes its title directly
from O'Hara's book.
</item 32>

<item 33>
George C. Webb
George C. Webb was an American art director. He was nominated for four Academy Awards in the category Best Art Direction.
</item 33>

<item 34>
Election 2
Election 2 (literal title: "Black Society: Harmony is a Virtue"), also known as Triad Election in the United States, is a 2006 Category III Hong Kong crime film
directed by Johnnie To with a large ensemble cast that includes Louis Koo, Simon Yam and Nick Cheung. A sequel to the 2005 film "Election", the film concludes
the events of the first film centring on Lok (Yam), who this time struggles to keep his title as triad boss as a triad re-election draws near, while Jimmy (Koo)
attempts to retire as a triad to become a legitimate businessman.
</item 34>

<item 35>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 35>

<item 36>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 36>

<item 37>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 37>

<item 38>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 38>

<item 39>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 39>

<item 40>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) has been awarded annually, since 1901, to an author from any country who has, in the words of
the will of Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal direction ''(original Swedish: den som inom litteraturen
har producerat det mest framstående verket i en idealisk riktning). Though individual works are sometimes cited as being particularly noteworthy, here`` work''
refers to an author's work as a whole. The Swedish Academy decides who, if anyone, will receive the prize in any given year. The academy announces the name of
the chosen laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895; the others are the Nobel Prize in
Chemistry, Nobel Prize in Physics, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 40>

<item 41>
Guilty of Treason
Guilty of Treason is a 1950 American drama film directed by Felix E. Feist and starring Charles Bickford, Bonita Granville and Paul Kelly. Also known by the
alternative title Treason, it is an anti-communist and anti-Soviet film about the story of József Mindszenty, a Roman Catholic cardinal from Hungary. Mindszenty
spoke out against the Nazi occupation of his country during World War II, as well as the later Communist regime. Because of his opposition to the Soviet regime,
Mindszenty was arrested and tortured. After his release, he took refuge in the US Embassy in Budapest for many years, maintaining his support for the Hungarians
who wanted an end to the Russian occupation.
</item 41>

<item 42>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 42>

<item 43>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war, and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 43>

<item 44>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 44>

<item 45>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 45>

<item 46>
The Denial
The Denial is a 1925 American silent drama film directed by Hobart Henley. The film stars Claire Windsor, Bert Roach, William Haines, Lucille Ricksen and Robert
Agnew. The film was written by Agnes Christine Johnston based on the play "The Square Peg" by Lewis Beach.
</item 46>

<item 47>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) is a Swedish literature prize that is awarded annually, since 1901, to an author from any
country who has, in the words of the will of Swedish industrialist Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal
direction ''(original Swedish:`` den som inom litteraturen har producerat det mest framstående verket i en idealisk riktning''). Though individual works are
sometimes cited as being particularly noteworthy, the award is based on an author's body of work as a whole. The Swedish Academy decides who, if anyone, will
receive the prize. The academy announces the name of the laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel
in 1895. It will not be awarded in 2018, but two names will be awarded in 2019.
</item 47>

<item 48>
List of awards and nominations received by Game of Thrones
Actor Character Category Seasons 5 6 7 Peter Dinklage Tyrion Lannister Supporting Actor Won Nominated Nominated Nominated Won Nominated Won Lena Headey Cersei
Lannister Supporting Actress Nominated Nominated Nominated Nominated Diana Rigg Olenna Tyrell Guest Actress Nominated Nominated Nominated Nominated Emilia
Clarke Daenerys Targaryen Supporting Actress Nominated Nominated Nominated Kit Harington Jon Snow Supporting Actor Nominated Maisie Williams Arya Stark
Supporting Actress Nominated Max von Sydow Three - eyed Raven Guest Actor Nominated Nikolaj Coster - Waldau Jaime Lannister Supporting Actor Nominated
</item 48>

<item 49>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 49>

<item 50>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 50>

<item 51>
Night Alarm
Night Alarm is a 1934 American drama film directed by Spencer Gordon Bennet and starring Bruce Cabot as a down on his luck reporter, Hal Ashby, who tries to
make a name for himself by investigating a series of bizarre arson attacks. The film, which was a hit in movie theatres at the time, is now widely available in
the public domain.
</item 51>

<item 52>
The Dream Life of Balso Snell
The Dream Life of Balso Snell is a 1931 novel by American author Nathanael West. West's first novel, it presents a young man's immature and cynical search for
meaning in a series of dreamlike encounters inside the entrails of the Trojan Horse.
</item 52>

<item 53>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 53>

<item 54>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 54>

<item 55>
Oscar Saul
Oscar Saul (December 26, 1912, New York City – May 23, 1994, Los Angeles) was an American writer. Saul wrote or collaborated on the screenplays for numerous
movies from the 1940s through to the early 1980s. His best-known work was on the screen adaptation of Tennessee Williams' "A Streetcar Named Desire".
</item 55>

<item 56>
And Things That Go Bump in the Night
And Things That Go Bump in the Night is a play by Terrence McNally. It premiered on February 4, 1964 at the Guthrie Theater in Minneapolis and ran on Broadway
in 1965 for 16 performances. McNally was awarded a Rockefeller Foundation grant to write this play.
</item 56>

<item 57>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 57>

<item 58>
All the King's Men (1949 film)
All the King's Men is a 1949 American film noir written, produced, and directed by Robert Rossen. It is based on the Robert Penn Warren novel of the same name.
The triple Oscar-winning production features Broderick Crawford in the role of the ambitious and sometimes ruthless politician, Willie Stark.
</item 58>

<item 59>
Field of Dreams
Field of Dreams is a 1989 American fantasy - drama sports film directed by Phil Alden Robinson, who also wrote the screenplay, adapting W.P. Kinsella's novel
Shoeless Joe. It stars Kevin Costner, Amy Madigan, James Earl Jones, Ray Liotta and Burt Lancaster in his final role. It was nominated for three Academy Awards,
including for Best Original Score, Best Adapted Screenplay and Best Picture.
</item 59>

<item 60>
David Means
David Means (born October 17, 1961) is an American short story writer and novelist based in Nyack, New York. His stories have appeared in many publications,
including "Esquire", "The New Yorker", and "Harper's". They are frequently set in the Midwest or the Rust Belt, or along the Hudson River in New York.
</item 60>

<item 61>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 61>

<item 62>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 62>

<item 63>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 63>

<item 64>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 64>

<item 65>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 65>

<item 66>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 66>

<item 67>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 67>

<item 68>
John Burroughs Medal
The "John Burroughs Medal" , named for nature writer John Burroughs (1837–1921), is awarded each year in April by the John Burroughs Association to the author
of a book that the association has judged to be distinguished in the field of natural history. Only twice has the award been given to a work of fiction.
</item 68>

<item 69>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 69>

<item 70>
Dan Fitzsimons
Dan Fitzsimons (born February 26, 1969) is an American screenwriter who has written a miniseries and two television movies. He co-wrote the miniseries
"Blackout" (2012) and wrote the TV movie "Desolation Canyon" (2006). He received the story credit for "Ring of Death" (2008) and was an associate producer for
the horror film "The Season" (2008) which was an official selection at Screamfest 2008. Raised in Janesville, Wisconsin, Fitzsimons attended Joseph A. Craig
High School.
</item 70>

<item 71>
The King's Speech
The King's Speech is a 2010 British historical drama film directed by Tom Hooper and written by David Seidler. Colin Firth plays the future King George VI who,
to cope with a stammer, sees Lionel Logue, an Australian speech and language therapist played by Geoffrey Rush. The men become friends as they work together,
and after his brother abdicates the throne, the new king relies on Logue to help him make his first wartime radio broadcast on Britain's declaration of war on
Germany in 1939.
</item 71>

<item 72>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 72>

<item 73>
Romance on Film, Romance on Broadway
Romance on Film, Romance on Broadway is a 2000 album by American vocalist Michael Feinstein arranged by Alan Broadbent and John Oddo. It was Feinstein's third
album for the Concord label.
</item 73>

<item 74>
BBC African Footballer of the Year
BBC African Footballer of the Year Presented by BBC World Service First awarded 1992 Currently held by Mohamed Salah Television / radio coverage Network BBC
</item 74>

<item 75>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 75>

<item 76>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 76>

<item 77>
In Dubious Battle
In Dubious Battle is a novel by John Steinbeck, written in 1936. The central figure of the story is an activist attempting to organize abused laborers in order
to gain fair wages and working conditions.
</item 77>

<item 78>
Petter Næss
Petter Næss (born 14 March 1960 in Oslo, Norway) is a Norwegian actor and film director. His first film as a director was the comedy "Absolutt blåmandag" in
1999. Næss is best known for his work directing two of the three films about Ingvar Ambjørnsen's Elling character, "Elling" (2000), which was nominated for the
foreign language film Oscar and "Elsk meg i morgen" (Love Me Tomorrow), (2005), in addition to "Bare Bea" (2003), "Mozart and the Whale" (2005) and "Hoppet"
("The Jump", 2007) in Sweden. In 2008 Næss portrayed the war hero Martin Linge in the movie "Max Manus".
</item 78>

<item 79>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut.
</item 79>

<item 80>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 80>

<item 81>
13 Hours by Air
13 Hours by Air (also known as 20 Hours by Air) is a 1936 drama film made by Paramount Pictures and directed by Mitchell Leisen. The film stars Fred MacMurray
and Joan Bennett. The screenplay was written by Kenyon Nicholson and Bogart Rogers, based on story "Wild Wings" by Bogart Rogers and Frank Mitchell Dazey. "13
Hours by Air" was also the forerunner of the disaster film, a genre featuring a complex, heavily character-driven ensemble cast film, exploring the personal
dramas and interactions that develop among the passengers and crew as they deal with a deadly onboard emergency.
</item 81>

<item 82>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 82>

<item 83>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 83>

<item 84>
Revolutionary Road (film)
In 1948, Frank Wheeler (DiCaprio) meets April (Winslet) at a party. He is a longshoreman, hoping to be a cashier; she wants to be an actress. Frank later
secures a sales position with Knox Machines, for which his father worked for 20 years, and April and he marry. The Wheelers move to 115 Revolutionary Road in
suburban Connecticut when April becomes pregnant.
</item 84>

<item 85>
Stephen Trombley
Stephen Trombley (Born Star Lake, New York, 8 December 1954) is an American author, filmmaker and musician. He took British citizenship in 2003 and is a dual
national. He is president of the independent film and television production company Worldview Pictures.
</item 85>

<item 86>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 86>

<item 87>
Tell the Truth and Run: George Seldes and the American Press
Tell the Truth and Run: George Seldes and the American Press is a 1996 documentary film about the author and critic George Seldes directed by Rick Goldsmith. It
was nominated for an Academy Award for Best Documentary Feature.
</item 87>

<item 88>
Nansen Refugee Award
The UNHCR Nansen Refugee Award is awarded annually by the United Nations High Commissioner for Refugees (UNHCR) to an individual, group, or organization in
recognition of outstanding service to the cause of refugees, displaced or stateless people. It was established in 1954.
</item 88>

<item 89>
Living Out Loud
Living Out Loud is a 1998 comedy-drama film written and directed by Richard LaGravenese and set in New York City, starring Holly Hunter, Danny DeVito, Queen
Latifah, Martin Donovan, and Elias Koteas.
</item 89>

<item 90>
The Day After Trinity
The Day After Trinity (a.k.a. The Day After Trinity: J. Robert Oppenheimer and the Atomic Bomb) is a 1980 documentary film directed and produced by Jon H. Else
in association with KTEH public television in San Jose, California. The film tells the story of J. Robert Oppenheimer (1904–1967), the theoretical physicist who
led the effort to build the first atomic bomb, tested in July 1945 at Trinity site in New Mexico. Featuring candid interviews with several Manhattan Project
scientists, as well as newly declassified archival footage, "The Day After Trinity" was nominated for an Academy Award for Best Documentary Feature of 1980, and
received a Peabody Award in 1981.
</item 90>

<item 91>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 91>

<item 92>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 92>

<item 93>
Ernest K. Gann
Ernest Kellogg Gann (October 13, 1910 – December 19, 1991) was an American aviator, author, sailor, and conservationist. He is known for his novels "Island in
the Sky" and "The High and the Mighty" and his classic memoir of early commercial aviation "Fate Is the Hunter", all of which were made into major motion
pictures.
</item 93>

<item 94>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 94>

<item 95>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 95>

<item 96>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 96>

<item 97>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 97>

<item 98>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomer college friends, who attended the University of Michigan, reunite
after 15 years when one of their old comrades, Alex, commits suicide without warning. Kevin Costner was cast as Alex, but all scenes showing his face were cut.
</item 98>

<item 99>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 99>

<item 100>
Robert O'Connor (author)
Robert O'Connor (born 1959) is an American novelist, hailed as one of the most promising young American novelists and the author of a novel, "Buffalo Soldiers",
the basis for the 2001 movie of the same name.
</item 100>
=== END ITEM id=dffd49c82a94100f ===

=== ITEM id=b0fc0fc1337a4498 ===
Gold sentences and facts:
Sentence 0: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 0.0: Orlando furioso RV 819 is associated with Teatro San Angelo in Venice, 1714.
  Fact 0.1: Orlando furioso RV 819 is a three-act opera.
  Fact 0.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 0.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 0.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 0.5: Giovanni Alberto Ristori's 'Orlando furioso' was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 0.6: Music from Ristori's 'Orlando furioso' survives in a few fragments retained in the score of RV 819.
  Fact 0.7: Vivaldi's first cataloguer Peter Ryom did not assign the opera an RV number.
  Fact 0.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 0.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623-25, and again in 1635-36, 1655, and 1664.
  Fact 1.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.8: The plague of 1576-77 killed 50,000 in Venice, almost a third of the population.
  Fact 1.9: The Italian Plague of 1629-1631 was a late outbreak in central Europe.
  Fact 1.10: The Italian Plague of 1629-1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.11: The Great Plague of Vienna in 1679 was a late outbreak in central Europe.
  Fact 1.12: Over 60% of Norway's population died in 1348-50.
  Fact 1.13: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28 August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor Charles VI of Austria.
  Fact 2.0: La Silvia (RV 734) is a 'dramma pastorale per musica' in three acts by Antonio Vivaldi.
  Fact 2.1: La Silvia has an Italian libretto by Enrico Bissari.
  Fact 2.2: La Silvia was first performed on 28 August 1721.
  Fact 2.3: La Silvia was first performed at the Teatro Regio Ducale in Milan.
  Fact 2.4: The first performance of La Silvia was on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine.
  Fact 2.5: Elisabeth Christine was the wife of Emperor Charles VI of Austria.

Retrieved items:
<item 1>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 1>

<item 2>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 2>

<item 3>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 3>

<item 4>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 4>

<item 5>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 5>

<item 6>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 6>

<item 7>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 7>

<item 8>
Venice
Venice (/ ˈvɛnɪs /, VEN - iss; Italian: Venezia (veˈnɛttsja) (listen); Venetian: Venesia, Venexia (veˈnɛsja)) is a city in northeastern Italy and the capital of
the Veneto region. It is situated across a group of 118 small islands that are separated by canals and linked by 400 bridges. The islands are located in the
shallow Venetian Lagoon, an enclosed bay that lies between the mouths of the Po and the Piave rivers (more exactly between the Brenta and the Sile). Parts of
Venice are renowned for the beauty of their settings, their architecture, and artwork. The lagoon and a part of the city are listed as a UNESCO World Heritage
Site.
</item 8>

<item 9>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 9>

<item 10>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 10>
=== END ITEM id=b0fc0fc1337a4498 ===

=== ITEM id=e4676d6d2302d6ad ===
Gold sentences and facts:
Sentence 0: After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed his name to "Edward G. Robinson" (the G. standing for his original surname).
  Fact 0.0: After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States.
  Fact 0.1: Robinson arrived in New York City on February 21, 1904.
  Fact 0.2: Robinson wrote 'At Ellis Island I was born again'.
  Fact 0.3: Robinson wrote 'Life for me began when I was 10 years old.'
  Fact 0.4: Robinson grew up on the Lower East Side.
  Fact 0.5: Robinson had his Bar Mitzvah at First Roumanian-American Congregation.
  Fact 0.6: Robinson attended Townsend Harris High School.
  Fact 0.7: Robinson attended the City College of New York.
  Fact 0.8: Robinson planned to become a criminal attorney.
  Fact 0.9: An interest in acting and performing in front of people led Robinson to win an American Academy of Dramatic Arts scholarship.
  Fact 0.10: After winning the scholarship, Robinson changed his name to 'Edward G. Robinson'.
  Fact 0.11: The G. in 'Edward G. Robinson' stands for Robinson's original surname.
Sentence 1: The Woman in the Window is a 1944 American film noir directed by Fritz Lang and starring Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea. It tells the story of psychology professor Richard Wanley (Edward G. Robinson) who meets and becomes enamored with a young femme fatale.
  Fact 1.0: The Woman in the Window is a 1944 American film noir.
  Fact 1.1: The Woman in the Window was directed by Fritz Lang.
  Fact 1.2: The Woman in the Window stars Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea.
  Fact 1.3: The Woman in the Window tells the story of psychology professor Richard Wanley.
  Fact 1.4: Richard Wanley is played by Edward G. Robinson in The Woman in the Window.
  Fact 1.5: Richard Wanley meets a young femme fatale in The Woman in the Window.
  Fact 1.6: Richard Wanley becomes enamored with the young femme fatale.

Retrieved items:
<item 1>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 1>

<item 2>
Woman with a Lute
Woman with a Lute, also known as Woman with a Lute Near a Window, is a painting created about 1662–1663 by Dutch painter Johannes Vermeer and now at the
Metropolitan Museum of Art in New York.
</item 2>

<item 3>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 3>

<item 4>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 4>

<item 5>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 5>

<item 6>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 6>

<item 7>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 7>

<item 8>
Separate Lies
Separate Lies is a 2005 British drama film directed by Julian Fellowes, who also wrote the screenplay, updating the 1951 novel "A Way Through the Wood" by Nigel
Balchin, which had already been turned into a stage play under the title "Waiting for Gillian" in 1957. The film stars Tom Wilkinson, Emily Watson and Rupert
Everett. "Separate Lies" marked the directorial debut of Julian Fellowes, who had worked mostly as an actor and won an Academy Award with his screenplay for
Robert Altman's "Gosford Park".
</item 8>

<item 9>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 9>

<item 10>
The Woman in the Window
The Woman in the Window is a 1944 American film noir directed by Fritz Lang and starring Edward G. Robinson, Joan Bennett, Raymond Massey, and Dan Duryea. It
tells the story of psychology professor Richard Wanley (Edward G. Robinson) who meets and becomes enamored with a young femme fatale.
</item 10>
=== END ITEM id=e4676d6d2302d6ad ===
