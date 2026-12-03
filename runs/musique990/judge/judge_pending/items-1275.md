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

This file has 8 items.

=== ITEM id=990b09766768c766 ===
Gold sentences and facts:
Sentence 0: When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer, happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however, is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change Dottie's mind. Dottie agrees, but only for her sister's sake.
  Fact 0.0: World War II threatens to shut down Major League Baseball.
  Fact 0.1: Candy magnate and Cubs owner Walter Harvey, played by Garry Marshall, persuades his fellow owners to bankroll a women's league.
  Fact 0.2: Ira Lowenstein, played by David Strathairn, is put in charge of the women's league.
  Fact 0.3: Ernie Capadino, played by Jon Lovitz, is sent out to recruit players.
  Fact 0.4: Capadino attends an industrial-league softball game in rural Oregon.
  Fact 0.5: Capadino likes what he sees in Dottie, the catcher for a local dairy's team.
  Fact 0.6: Dottie turns down Capadino's offer.
  Fact 0.7: Dottie is happy with her simple farm life.
  Fact 0.8: Dottie is waiting for her husband Bob, played by Bill Pullman, to come back from the war.
  Fact 0.9: Kit, Dottie's sister and teammate, is played by Lori Petty.
  Fact 0.10: Kit is desperate to get away and make something of herself.
  Fact 0.11: Capadino is not impressed by Kit's hitting performance.
  Fact 0.12: Capadino agrees to take Kit along if Kit can change Dottie's mind.
  Fact 0.13: Dottie agrees, but only for her sister Kit's sake.
Sentence 1: Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was launched by the film.
  Fact 1.0: Thelma & Louise is a 1991 American road film.
  Fact 1.1: Thelma & Louise was directed by Ridley Scott.
  Fact 1.2: Thelma & Louise was written by Callie Khouri.
  Fact 1.3: Geena Davis stars as Thelma in Thelma & Louise.
  Fact 1.4: Susan Sarandon stars as Louise in Thelma & Louise.
  Fact 1.5: Thelma and Louise are two friends who embark on a road trip with unforeseen consequences.
  Fact 1.6: The supporting cast of Thelma & Louise includes Harvey Keitel.
  Fact 1.7: The supporting cast of Thelma & Louise includes Michael Madsen.
  Fact 1.8: The supporting cast of Thelma & Louise includes Brad Pitt.
  Fact 1.9: Brad Pitt's career was launched by Thelma & Louise.

Retrieved items:
<item 1>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 1>

<item 2>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 2>

<item 3>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 3>

<item 4>
Thelma & Louise
Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise,
two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was
launched by the film.
</item 4>

<item 5>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 5>

<item 6>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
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
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 9>

<item 10>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 10>

<item 11>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 11>

<item 12>
The Two of Us: My Life with John Thaw
The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of
both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
</item 12>

<item 13>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 13>

<item 14>
Thelma & Louise
Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis
as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael
Madsen, and Brad Pitt, whose career was launched by the film.
</item 14>

<item 15>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 15>

<item 16>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 16>

<item 17>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 17>

<item 18>
Female buddy film
A female buddy film is a type of buddy film in which the main characters are females, and the film's events center on their situations. The cast may is often
mainly female, depending on the plot. "The female buddy film is a recent trend in mainstream cinema. "Thelma & Louise" with its darker themes, remains one of
the most notable female buddy films to date and had a similar popular impact as "Butch Cassidy and the Sundance Kid" in the early 1990s. Similar films also
paved the way for onscreen female friendships such as that between Evelyn Couch and Ninny Threadgoode in "Fried Green Tomatoes". Other popular duos include
those in "Waiting to Exhale" and "Walking and Talking"."
</item 18>

<item 19>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 19>

<item 20>
List of Bewitched characters
Louise Tate (Irene Vernon, and, after Vernon's departure from the show, Kasey Rogers) is Larry's wife and Samantha's closest mortal friend. Louise Tate was
played by Irene Vernon during the first two seasons and then replaced by Kasey Rogers, who wore a short black wig to appear similar to Vernon. According to
Rogers,
</item 20>
=== END ITEM id=990b09766768c766 ===

=== ITEM id=bd80b1a963293484 ===
Gold sentences and facts:
Sentence 0: Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
  Fact 0.0: Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew.
  Fact 0.1: Darlings was released on March 18, 2014.
Sentence 1: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of Broken Social Scene.
  Fact 1.0: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter.
  Fact 1.1: Kevin Drew, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene.
  Fact 1.2: Kevin Drew was also part of the lesser-known KC Accidental.
  Fact 1.3: KC Accidental consisted of Kevin Drew and Charles Spearin.
  Fact 1.4: Charles Spearin is another current member of Broken Social Scene.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the station directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the TTC leased the station in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The station was leased to Coach Canada and Greyhound Canada for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Art Deco style terminal was the home base for Gray Coach.
  Fact 2.9: Gray Coach was an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open-air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 1>

<item 2>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 2>

<item 3>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 3>

<item 4>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 4>

<item 5>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 5>

<item 6>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 6>

<item 7>
Danko Jones
Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox
(drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
</item 7>

<item 8>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 8>

<item 9>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 9>

<item 10>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 10>
=== END ITEM id=bd80b1a963293484 ===

=== ITEM id=ec928f58d48317f5 ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: One of the three Sno*Drift rallies is the national championship event covering both days of rallying.
  Fact 0.5: Two regional rally events each cover one of the two days of rallying.
  Fact 0.6: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality by land area in Georgia is Augusta.
  Fact 1.3: Augusta is a consolidated city-county.
  Fact 1.4: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.5: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.6: Edge Hill covers 0.18 sq mi (0.47 km).
  Fact 1.7: Santa Claus covers 0.18 sq mi (0.47 km).
Sentence 2: WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC also owns WSEG at Savannah and WFNS at Blackshear.
  Fact 2.0: WSFN (790 AM) is a sports radio station in Brunswick, Georgia.
  Fact 2.1: WSFN programming is simulcast on WFNS 1350 AM.
  Fact 2.2: WSFN programming is simulcast on W279BC 103.7 FM.
  Fact 2.3: Southern Media Interactive LLC also owns WSEG at Savannah.
  Fact 2.4: Southern Media Interactive LLC also owns WFNS at Blackshear.
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881.
  Fact 3.6: Alpena Power Company was founded by George N. Fletcher.

Retrieved items:
<item 1>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 1>

<item 2>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 2>

<item 3>
Grant Park, Atlanta
Grant Park refers to the oldest city park in Atlanta, Georgia, United States, as well as the Victorian neighborhood surrounding it.
</item 3>

<item 4>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 4>

<item 5>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 5>

<item 6>
List of municipalities in Georgia (U.S. state)
The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents.
The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied
for the smallest at 0.18 sq mi (0.47 km) each.
</item 6>

<item 7>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 7>

<item 8>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 8>

<item 9>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 9>

<item 10>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 10>
=== END ITEM id=ec928f58d48317f5 ===

=== ITEM id=643dac6567e35a85 ===
Gold sentences and facts:
Sentence 0: Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and screenwriter.
  Fact 0.0: Margaret Mayo was born Lillian Elizabeth Slatten.
  Fact 0.1: Margaret Mayo was born on November 19, 1882 in Brownsville, Illinois.
  Fact 0.2: Margaret Mayo died on February 25, 1951.
  Fact 0.3: Margaret Mayo was an American actress.
  Fact 0.4: Margaret Mayo was an American playwright.
  Fact 0.5: Margaret Mayo was an American screenwriter.
Sentence 1: WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
  Fact 1.0: WLUJ is a Christian radio station licensed to Springfield, Illinois.
  Fact 1.1: WLUJ broadcasts on 89.7 MHz FM.
  Fact 1.2: WLUJ is owned by Cornerstone Community Radio.
Sentence 2: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 2.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 2.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 2.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 2.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 2.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 2.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 2.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 2.7: By 1832, the town renamed itself Springfield after Springfield, Massachusetts.
  Fact 2.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 2.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 2.10: Springfield, Massachusetts built itself up from frontier outpost to national power through ingenuity.
  Fact 2.11: Springfield, Massachusetts was an example that the newly named Springfield, Illinois, sought to emulate.
  Fact 2.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 2.13: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 2.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 2.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 2.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 2.17: Abraham Lincoln and his associates were nicknamed the Long Nine.
  Fact 2.18: The Long Nine had a combined height of 54 feet (16 m).
Sentence 3: The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount Pictures.
  Fact 3.0: The Poor Boob is a lost 1919 American silent comedy film.
  Fact 3.1: The Poor Boob was directed by Donald Crisp.
  Fact 3.2: The Poor Boob was written by Margaret Mayo, Z. Wall Covington and Gardner Hunting.
  Fact 3.3: The Poor Boob stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins.
  Fact 3.4: The Poor Boob was released on March 9, 1919.
  Fact 3.5: The Poor Boob was released by Paramount Pictures.

Retrieved items:
<item 1>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 1>

<item 2>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 2>

<item 3>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 3>

<item 4>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 4>

<item 5>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 5>

<item 6>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 6>

<item 7>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 7>

<item 8>
WJLU
WJLU is a Christian radio station broadcasting on 89.7 FM, licensed to New Smyrna Beach, Florida, and serving Daytona Beach, Florida, New Smyrna Beach, Florida,
and Deltona, Florida. The station's format consists of Christian contemporary music and Christian talk and teaching. WJLU's programming is also heard on sister
station WJLH 90.3 in Flagler Beach, Florida, and is heard locally on translators in Daytona Beach, Florida, DeLand, Florida, and Deltona, Florida. The station
began broadcasting on October 7, 1989, and had an ERP of 1,000 watts at 200 feet.
</item 8>

<item 9>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 9>

<item 10>
Warsaw
Warsaw remained the capital of the Polish–Lithuanian Commonwealth until 1796, when it was annexed by the Kingdom of Prussia to become the capital of the
province of South Prussia. Liberated by Napoleon's army in 1806, Warsaw was made the capital of the newly created Duchy of Warsaw. Following the Congress of
Vienna of 1815, Warsaw became the centre of the Congress Poland, a constitutional monarchy under a personal union with Imperial Russia. The Royal University of
Warsaw was established in 1816.
</item 10>
=== END ITEM id=643dac6567e35a85 ===

=== ITEM id=8561fca1931fd4bb ===
Gold sentences and facts:
Sentence 0: ``Niagara ''The Office episode Episode no. Season 6 Episode 4 / 5 Directed by Paul Feig Written by Greg Daniels Mindy Kaling Production code 604 / 605 Original air date October 8, 2009 Running time 44 minutes Guest appearance (s) Linda Purl as Helene Beesly Anna Camp as Penny Beesly Kelen Coleman as Isabel Poreba Tug Coker as Pete Halpert Michelle Gunn as the hotel receptionist Rick Overton as William Beesly Robert Pine as Gerald Halpert Blake Robbins as Tom Halpert Bobby Ray Shafer as Bob Vance Perry Smith as Betsy Halpert Peggy Stewart as Sylvia Episode chronology ← Previous`` The Promotion'' Next → ``Mafia ''The Office (U.S. season 6) List of The Office (U.S. TV series) episodes
  Fact 0.0: 'Niagara' is an episode of The Office.
  Fact 0.1: 'Niagara' is Season 6 Episode 4 / 5 of The Office.
  Fact 0.2: 'Niagara' was directed by Paul Feig.
  Fact 0.3: 'Niagara' was written by Greg Daniels and Mindy Kaling.
  Fact 0.4: 'Niagara' has production code 604 / 605.
  Fact 0.5: 'Niagara' originally aired October 8, 2009.
  Fact 0.6: 'Niagara' has a running time of 44 minutes.
  Fact 0.7: Linda Purl guest-starred as Helene Beesly in 'Niagara'.
  Fact 0.8: Anna Camp guest-starred as Penny Beesly in 'Niagara'.
  Fact 0.9: Kelen Coleman guest-starred as Isabel Poreba in 'Niagara'.
  Fact 0.10: Tug Coker guest-starred as Pete Halpert in 'Niagara'.
  Fact 0.11: Michelle Gunn guest-starred as the hotel receptionist in 'Niagara'.
  Fact 0.12: Rick Overton guest-starred as William Beesly in 'Niagara'.
  Fact 0.13: Robert Pine guest-starred as Gerald Halpert in 'Niagara'.
  Fact 0.14: Blake Robbins guest-starred as Tom Halpert in 'Niagara'.
  Fact 0.15: Bobby Ray Shafer guest-starred as Bob Vance in 'Niagara'.
  Fact 0.16: Perry Smith guest-starred as Betsy Halpert in 'Niagara'.
  Fact 0.17: Peggy Stewart guest-starred as Sylvia in 'Niagara'.
  Fact 0.18: The episode before 'Niagara' is 'The Promotion'.
  Fact 0.19: The episode after 'Niagara' is 'Mafia'.
  Fact 0.20: 'Niagara' is part of The Office (U.S. season 6).
  Fact 0.21: 'Niagara' is listed in the List of The Office (U.S. TV series) episodes.
Sentence 1: The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes (hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin together so Jim can pursue his dream job.
  Fact 1.0: The 'will they or won't they' tension between Jim and Pam is a strong storyline in the early episodes of The Office.
  Fact 1.1: The Jim and Pam storyline encompasses much of Seasons 1 to 3.
  Fact 1.2: In the opener of Season 4, Jim and Pam are revealed to be dating.
  Fact 1.3: As a result, other character romances, such as the romance between Dwight Schrute and Angela Martin, move more toward the forefront of episodes.
  Fact 1.4: Dwight Schrute and Angela Martin are fellow co-workers.
  Fact 1.5: In Season 6, Jim and Pam are married in the season's 4th and 5th episodes, which are hour long.
  Fact 1.6: Bringing together the two lead love interests in a television series is considered noteworthy by many television critics.
  Fact 1.7: Bringing together the two lead love interests in a television series is often thought to be a risky venture.
  Fact 1.8: Jim and Pam's child is born in the second half of Season 6.
  Fact 1.9: Jim and Pam's child is born during another hour-long episode, 'The Delivery'.
  Fact 1.10: Pam and Jim's second child is born during season 8.
  Fact 1.11: In season 9, Jim takes up a second job in Philadelphia.
  Fact 1.12: In season 9, Jim and Pam's marriage becomes strained.
  Fact 1.13: Jim and Pam ultimately decide to leave Dunder Mifflin together.
  Fact 1.14: Jim and Pam decide to leave Dunder Mifflin so Jim can pursue his dream job.

Retrieved items:
<item 1>
Pam Beesly
Jim and Pam marry early in the season, at Niagara Falls, during the highly anticipated, hour long episode, ``Niagara ''. The ending of the episode, in which
their co-workers dance down the aisle, is an imitation of a viral YouTube video -- JK Wedding Entrance Dance. Following the wedding, a multi-episode story arc
begins in which it is revealed that Michael hooked up with Pam's mother the night of the wedding. The two break up during`` Double Date'', an episode that ends
with Pam slapping Michael in response to his actions.
</item 1>

<item 2>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 2>

<item 3>
Jim Halpert
In ``The Merger '', Jim's and Pam's reunion is awkward. Pam is overjoyed, but Jim is clearly uncomfortable. He lets Pam know that he is seeing someone, and
gradually Karen is introduced as his girlfriend. As Jim settles back in at Scranton, he uses his promotion as an excuse to avoid his old interactions and pranks
with Pam, claiming that pulling pranks is not appropriate for his position. However, in time, Jim does return to his old ways, especially targeting Andy
Bernard, a Stamford transfer, and Dwight.
</item 3>

<item 4>
Pam Beesly
Season three marks a turning point for Pam's character: she gains self - confidence and appears less passive and more self - assured as the season progresses.
In ``Gay Witch Hunt, ''the season's opener, it is revealed that Pam got cold feet before her wedding and did not marry Roy after all, and that Jim transferred
to a different Dunder Mifflin branch, in Stamford, shortly after Pam rejected him a second time, after their kiss. Pam moves into her own apartment, begins
taking art classes, a pursuit that Roy had previously dismissed as a waste of time, and buys a new car, a blue Toyota Yaris. Jim returns to Scranton later on as
a result of`` The Merger'', and brings along a female co-worker, Karen Filippelli, whom he begins dating. Jim and Pam appeared to have ended all communication
after Jim transfers to the Stamford branch (aside from an episode in which Jim accidentally calls Pam at the end of the work day), and their episodes together
following the branch merge are tense, despite both admitting to still harboring feelings for the other during the presence of the documentary cameras.
</item 4>

<item 5>
Pam Beesly
Pam participates in an art show, but few people attend. Her co-worker, Oscar, brings his partner along who, not knowing that Pam is standing behind him,
criticizes her work by proclaiming that ``real art requires courage. ''Oscar then goes on to say that courage is n't one of Pam's strong points. Affected by
this statement, Pam tells the documentary crew that she is going to be more honest, culminating in a dramatic coal walk during the next - to - last episode of
the season,`` Beach Games'', and a seemingly sincere speech to Jim in front of the entire office about their relationship. Michael also comes to the art show
and reveals his erratically kind heart and loyalty by buying, framing and hanging Pam's drawing of the Dunder Mifflin building in the office. In the season
finale, ``The Job, ''she leaves a friendly note in Jim's briefcase and an old memento depicting the 'gold medal' yogurt lid from the Office Olympics, which he
sees during an interview for a job at Corporate in New York City.
</item 5>

<item 6>
Pam Beesly
The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In
the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers
Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes
(hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought
to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born
during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin
together so Jim can pursue his dream job.
</item 6>

<item 7>
Pam Beesly
In the Season 5 premiere, ``Weight Loss '', Pam begins her three - month course at the Pratt Institute. In this episode, Jim proposes in the pouring rain at a
rest stop, saying that he`` ca n't wait''. In ``Business Trip '', Pam learns that she is failing one of her classes and will have to remain in New York another
three months to retake it. Although Jim is supportive and tells her he will wait for her to come back`` the right way'', she ultimately makes the decision to
return home, saying that she realized she hated graphic design and missed Scranton. A deleted scene for the episode shows Jim looking through Pam's graphic
design projects, which he thinks are ``cool '', as well as a notebook filled with pencil sketches, which he finds a lot more impressive than her graphic design
projects, implying her talents lie in hand - drawn works. In`` Two Weeks'', Pam agrees to become Michael's first saleswoman in his not - yet - established
company, The Michael Scott Paper Co., as a supportive Jim looks on.
</item 7>

<item 8>
The Delivery (The Office)
Pam's breastfeeding does not go well, and though a male lactation consultant (Lee Kirk, Jenna Fischer's husband, and at that time Jenna's fiance) is summoned to
provide apparently successful coaching, Cecelia still fails to ``latch ''properly. Against the advice of the nurse, Jim and Pam opt to have Cecelia spend the
night with them instead of in the nursery, and they are kept up long hours tending to her. A sleep - deprived Pam accidentally nurses a baby that belongs to a
new mom (Melissa Rauch) in the same hospital room. As Jim and Pam get ready to leave the hospital, Pam manages to breast feed Cecelia while Jim gets the car
(which is littered with parking tickets, thanks to Michael parking the car in an ambulance only zone).
</item 8>

<item 9>
Pam Beesly
While he is asked how he`` would function here in New York'', Jim is shown to have his mind back in Scranton, still distracted by the thought of Pam. Jim
withdraws his name from consideration and drives back to the office, where he interrupts a talking head Pam is doing for the documentary crew by asking her out
for dinner. She happily accepts, visibly moved, abandoning a train of thought about how she would be fine if Jim got the job and never came back to Scranton.
Karen quits soon after, becoming the regional manager at Dunder Mifflin's Utica branch.
</item 9>

<item 10>
Pam Beesly
When David Wallace makes an offer to buy the company Michael negotiates in order to get their jobs at Dunder Mifflin back instead, including adding Pam to the
sales team. In ``Company Picnic '', Pam, after dominating the company volleyball tournament, injures her ankle during a game and is taken to the hospital
against her wishes. At the hospital, the camera crew is stationed outside an exam room while a doctor updates Jim and Pam on her condition. There is no audio as
the camera shows Jim and Pam embrace, looking shocked and ecstatic. It is implied that she is pregnant and is confirmed in the Season 6 premiere,`` Gossip''.
</item 10>
=== END ITEM id=8561fca1931fd4bb ===

=== ITEM id=e16419b1dd0aa8f9 ===
Gold sentences and facts:
Sentence 0: When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since 1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
  Fact 0.0: World War II started in 1939.
  Fact 0.1: World War II divided the world into two alliances, the Allies and the Axis powers.
  Fact 0.2: The Allies included the United Kingdom and France at first in Europe.
  Fact 0.3: The Allies included China in Asia since 1937.
  Fact 0.4: The Soviet Union and the United States joined the Allies in 1941.
  Fact 0.5: The Axis powers consisted of Germany, Italy and Japan.
  Fact 0.6: During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy.
  Fact 0.7: The United States, United Kingdom, and Soviet Union emerged as the Big Three.
  Fact 0.8: The Republic of China and the Big Three were referred to as a trusteeship of the powerful.
  Fact 0.9: The Republic of China and the Big Three were recognized as the Allied Big Four in the Declaration by United Nations in 1942.
  Fact 0.10: The four countries were referred to as the Four Policemen of the Allies.
  Fact 0.11: The four countries were considered the primary victors of World War II.
  Fact 0.12: The importance of France was acknowledged by its inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
Sentence 1: The United Nations Security Council ``veto power ''refers to the power of the permanent members of the United Nations Security Council to veto any`` substantive'' resolution. A permanent member's abstention or absence does not prevent a draft resolution from being adopted. However, the veto power does not apply to ``procedural ''votes, as determined by the permanent members themselves. A permanent member can also block the selection of a Secretary - General, although a formal veto is unnecessary since the vote is taken behind closed doors.
  Fact 1.0: The United Nations Security Council veto power refers to the power of the permanent members to veto any substantive resolution.
  Fact 1.1: A permanent member's abstention or absence does not prevent a draft resolution from being adopted.
  Fact 1.2: The veto power does not apply to procedural votes.
  Fact 1.3: Procedural votes are determined by the permanent members themselves.
  Fact 1.4: A permanent member can also block the selection of a Secretary-General.
  Fact 1.5: A formal veto is unnecessary to block the selection of a Secretary-General because the vote is taken behind closed doors.
Sentence 2: During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
  Fact 2.0: During World War II, Hayek began the Abuse of Reason project.
  Fact 2.1: Hayek's goal was to show how a number of then-popular doctrines and beliefs had a common origin in some fundamental misconceptions about the social science.
  Fact 2.2: Hayek's philosophy of science has much in common with that of his good friend Karl Popper.
  Fact 2.3: Hayek was highly critical of what he termed scientism.
  Fact 2.4: Scientism is a false understanding of the methods of science that has been mistakenly forced upon the social sciences.
  Fact 2.5: Scientism is contrary to the practices of genuine science.
  Fact 2.6: Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view.
  Fact 2.7: The associationists' false view is that all scientific explanations are simple two-variable linear relationships.

Retrieved items:
<item 1>
Friedrich Hayek
Hayek's influence on the development of economics is widely acknowledged. Hayek is the second-most frequently cited economist (after Kenneth Arrow) in the Nobel
lectures of the prize winners in economics, which is particularly striking since his own lecture was critical of the field of orthodox economics and
neo-classical modelisation. A number of Nobel Laureates in economics, such as Vernon Smith and Herbert A. Simon, recognise Hayek as the greatest modern
economist. Another Nobel winner, Paul Samuelson, believed that Hayek was worthy of his award but nevertheless claimed that "there were good historical reasons
for fading memories of Hayek within the mainstream last half of the twentieth century economist fraternity. In 1931, Hayek's Prices and Production had enjoyed
an ultra-short Byronic success. In retrospect hindsight tells us that its mumbo-jumbo about the period of production grossly misdiagnosed the macroeconomics of
the 1927–1931 (and the 1931–2007) historical scene".
</item 1>

<item 2>
Friedrich Hayek
For Hayek, the supposedly stark difference between authoritarianism and totalitarianism has much importance and Hayek places heavy weight on this distinction in
his defence of transitional dictatorship. For example, when Hayek visited Venezuela in May 1981, he was asked to comment on the prevalence of totalitarian
regimes in Latin America. In reply, Hayek warned against confusing "totalitarianism with authoritarianism," and said that he was unaware of "any totalitarian
governments in Latin America. The only one was Chile under Allende". For Hayek, however, the word 'totalitarian' signifies something very specific: the want to
“organize the whole of society” to attain a “definite social goal” —which is stark in contrast to “liberalism and individualism”.
</item 2>

<item 3>
United Nations Security Council
The Security Council consists of fifteen members. The great powers that were the victors of World War II -- the Soviet Union (now represented by the Russian
Federation), the United Kingdom, France, the Republic of China (now represented by the People's Republic of China), and the United States -- serve as the body's
five permanent members. These permanent members can veto any substantive Security Council resolution, including those on the admission of new member states or
candidates for Secretary - General. The Security Council also has 10 non-permanent members, elected on a regional basis to serve two - year terms. The body's
presidency rotates monthly among its members.
</item 3>

<item 4>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 4>

<item 5>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 5>

<item 6>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 6>

<item 7>
Friedrich Hayek
In 1978, Hayek came into conflict with the Liberal Party leader, David Steel, who claimed that liberty was possible only with "social justice and an equitable
distribution of wealth and power, which in turn require a degree of active government intervention" and that the Conservative Party were more concerned with the
connection between liberty and private enterprise than between liberty and democracy. Hayek claimed that a limited democracy might be better than other forms of
limited government at protecting liberty but that an unlimited democracy was worse than other forms of unlimited government because "its government loses the
power even to do what it thinks right if any group on which its majority depends thinks otherwise".
</item 7>

<item 8>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 8>

<item 9>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 9>

<item 10>
United Nations Security Council veto power
The United Nations Security Council ``veto power ''refers to the power of the permanent members of the United Nations Security Council to veto any``
substantive'' resolution. A permanent member's abstention or absence does not prevent a draft resolution from being adopted. However, the veto power does not
apply to ``procedural ''votes, as determined by the permanent members themselves. A permanent member can also block the selection of a Secretary - General,
although a formal veto is unnecessary since the vote is taken behind closed doors.
</item 10>
=== END ITEM id=e16419b1dd0aa8f9 ===

=== ITEM id=ac9a43b0ce6ffbc0 ===
Gold sentences and facts:
Sentence 0: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 0.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu.
  Fact 0.1: Sindhu means "a large body of water", covering "river, ocean".
  Fact 0.2: Sindhu was used as the name of the Indus river.
  Fact 0.3: Sindhu also referred to the tributaries of the Indus river.
  Fact 0.4: Gavin Flood states that the actual term 'hindu' first occurs as "a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu)".
  Fact 0.5: The actual term 'hindu' more specifically occurs in the 6th-century BCE inscription of Darius I.
  Fact 0.6: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta.
  Fact 0.7: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India.
  Fact 0.8: The people of India were referred to as Hinduvān (Hindus) in the 8th century text Chachnama.
  Fact 0.9: Hindavī was used as the adjective for Indian in the 8th century text Chachnama.
  Fact 0.10: The term 'Hindu' in these ancient records is an ethno-geographical term.
  Fact 0.11: The term 'Hindu' in these ancient records did not refer to a religion.
  Fact 0.12: The Arabic equivalent Al-Hind likewise referred to the country of India.
Sentence 1: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 1.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 1.1: Mountbatten replied that on this question he would give complete assurance.
  Fact 1.2: Mountbatten said "I am a soldier and not a civilian."
  Fact 1.3: Mountbatten said that once partition was accepted in principle, he would issue orders to see that there were no communal disturbances anywhere in the country.
  Fact 1.4: Mountbatten said that if there should be the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud.
  Fact 1.5: Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".
  Fact 1.6: On 3 June 1947, the partition plan was accepted by the Congress Working Committee.
  Fact 1.7: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 1.8: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 1.9: Gandhi observed maun vrat (day of silence).
  Fact 1.10: Mountbatten visited Gandhi and said he hoped that Gandhi would not oppose the partition.
  Fact 1.11: Gandhi replied: "Have I ever opposed you?"
  Fact 1.12: Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report.
  Fact 1.13: The Radcliffe Line report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe.
  Fact 1.14: Pakistan came into being with two non-contiguous enclaves: East Pakistan (today Bangladesh) and West Pakistan.
  Fact 1.15: India geographically separated East Pakistan and West Pakistan.
  Fact 1.16: India was formed out of the majority Hindu regions of British India.
  Fact 1.17: Pakistan was formed from the majority Muslim areas of British India.
Sentence 2: Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti (1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
  Fact 2.0: Bedari is a Pakistani Urdu black and white film.
  Fact 2.1: Bedari was a classic melodious film of 1956.
  Fact 2.2: Bedari had an identical plot to the Indian film Jagriti (1954).
  Fact 2.3: Bedari had songs like those of Jagriti, with some words replaced.
  Fact 2.4: Bedari's music was taken directly from Jagriti.
  Fact 2.5: Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari.
  Fact 2.6: When Bedari was released in Pakistan in 1956, it made fabulous business in the first few weeks of exhibition.
  Fact 2.7: Pakistani cinemagoers realized that they were watching a plagiarized film.
  Fact 2.8: There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film Bedari.
  Fact 2.9: The Censor Board of Pakistan immediately put a ban on Bedari.

Retrieved items:
<item 1>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 1>

<item 2>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 2>

<item 3>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 3>

<item 4>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 4>

<item 5>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 5>

<item 6>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 6>

<item 7>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 7>

<item 8>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 8>

<item 9>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 9>

<item 10>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 10>
=== END ITEM id=ac9a43b0ce6ffbc0 ===

=== ITEM id=3aca327f2dc7adb1 ===
Gold sentences and facts:
Sentence 0: The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through Augrabies and Kakamas to Upington.
  Fact 0.0: The R359 is a regional route in the Northern Cape province of South Africa.
  Fact 0.1: The R359 runs along the south bank of the Orange River.
  Fact 0.2: The R359 runs from Augrabies Falls through Augrabies and Kakamas to Upington.
Sentence 1: Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho - elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365 m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed. Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes parts of Botswana (and hence of the Kalahari).
  Fact 1.0: The Orange River is also called the Gariep, Oranje, and Senqu River.
  Fact 1.1: The Orange River has a sunset view near Upington in the Northern Cape.
  Fact 1.2: The Orange River flows through Lesotho, South Africa, and Namibia.
  Fact 1.3: Right-bank tributaries of the Orange River are the Caledon River, Vaal River, and Fish River (Namibia).
  Fact 1.4: Landmarks of the Orange River include the Gariep Dam and Augrabies Falls.
  Fact 1.5: The Orange River's source is Thaba Putsoa, in the Maloti Mountains (Drakensberg), Lesotho, at an elevation of 3,350 m (10,991 ft).
  Fact 1.6: The Orange River's mouth is at Alexander Bay on the Atlantic Ocean.
  Fact 1.7: The Orange River is 2,200 km (1,367 mi) long.
  Fact 1.8: The Orange River basin is 973,000 km (375,677 sq mi).
  Fact 1.9: The Orange River's average discharge is 365 m/s (12,890 cu ft/s).
  Fact 1.10: The map shows the course and watershed of the Orange River, Caledon River and Vaal River.
  Fact 1.11: The map shows a conservative border for the watershed.
  Fact 1.12: The Kalahari basin is excluded from the map, as some sources say it is endorheic.
  Fact 1.13: Some other sources using computational methods show a basin which includes parts of Botswana, and hence of the Kalahari.

Retrieved items:
<item 1>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 1>

<item 2>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 2>

<item 3>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 3>

<item 4>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 4>

<item 5>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 5>

<item 6>
Eswatini
A small, landlocked kingdom, Swaziland is bordered in the North, West and South by the Republic of South Africa and by Mozambique in the East. Swaziland has a
land area of 17,364 km2. Swaziland has four separate geographical regions. These run from North to South and are determined by altitude. Swaziland is located at
approximately 26°30'S, 31°30'E. Swaziland has a wide variety of landscapes, from the mountains along the Mozambican border to savannas in the east and rain
forest in the northwest. Several rivers flow through the country, such as the Great Usutu River.
</item 6>

<item 7>
R359 (South Africa)
The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through
Augrabies and Kakamas to Upington.
</item 7>

<item 8>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 8>

<item 9>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 9>

<item 10>
Metsimotlhabe River
The Metsimotlhabe River is the largest river in the Kweneng District of Botswana, draining the area that lies to the south of Molepolole into the Notwane River,
in turn a tributary of the Limpopo River.
</item 10>
=== END ITEM id=3aca327f2dc7adb1 ===
