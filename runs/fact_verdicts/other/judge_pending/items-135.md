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

=== ITEM id=4c596aee4e5644f3 ===
Gold sentences and facts:
Sentence 0: The original start date was January 2002 , but was pushed to February 7 in Los Angeles , California . Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' . Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre - Dame - des - Victoires . Filming ended on May 12 in Montreal .
  Fact 0.0: The original start date was January 2002.
  Fact 0.1: The start date was pushed to February 7 in Los Angeles, California.
  Fact 0.2: Locations included Burbank.
  Fact 0.3: Locations included Downey.
  Fact 0.4: Locations included New York City.
  Fact 0.5: Locations included LA / Ontario International Airport.
  Fact 0.6: LA / Ontario International Airport doubled for Miami International Airport.
  Fact 0.7: Locations included Quebec City.
  Fact 0.8: Locations included Montreal.
  Fact 0.9: The film was shot in 147 locations.
  Fact 0.10: The film was shot in only 52 days.
  Fact 0.11: DiCaprio reflected that scenes thought to take three days took an afternoon.
  Fact 0.12: Filming ran from April 25 to 30 in Park Avenue.
  Fact 0.13: Park Avenue filming was just outside the Waldorf-Astoria Hotel.
  Fact 0.14: Production moved to Orange, New Jersey.
  Fact 0.15: Production returned to Brooklyn for bank and courthouse scenes.
  Fact 0.16: Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport.
  Fact 0.17: Quebec City was chosen for its European character.
  Fact 0.18: Quebec City was chosen for its French feel.
  Fact 0.19: Place Royale, within Old Quebec, stands for Montrichard.
  Fact 0.20: The church in the background of the arrest scene is Notre-Dame-des-Victoires.
  Fact 0.21: Filming ended on May 12 in Montreal.
Sentence 1: Catch Me If You Can is a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson . The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen , and Nathalie Baye in supporting roles .
  Fact 1.0: Catch Me If You Can is a 2002 American biographical crime film.
  Fact 1.1: Catch Me If You Can was directed by Steven Spielberg.
  Fact 1.2: Catch Me If You Can was co-produced by Steven Spielberg.
  Fact 1.3: Catch Me If You Can has a screenplay by Jeff Nathanson.
  Fact 1.4: The film is based on the life of Frank Abagnale.
  Fact 1.5: Frank Abagnale successfully performed cons worth millions of dollars before his 19th birthday.
  Fact 1.6: Frank Abagnale performed cons by posing as a Pan American World Airways pilot.
  Fact 1.7: Frank Abagnale performed cons by posing as a Georgia doctor.
  Fact 1.8: Frank Abagnale performed cons by posing as a Louisiana parish prosecutor.
  Fact 1.9: Abagnale's primary crime was check fraud.
  Fact 1.10: Abagnale became so experienced that the FBI eventually turned to him for help.
  Fact 1.11: The FBI turned to Abagnale for help in catching other checking forgers.
  Fact 1.12: The film stars Leonardo DiCaprio.
  Fact 1.13: The film stars Tom Hanks.
  Fact 1.14: Christopher Walken, Martin Sheen, and Nathalie Baye have supporting roles in the film.
Sentence 2: Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received positively by both critics and Abagnale .
  Fact 2.0: Development for the film started in 1980.
  Fact 2.1: Development did not progress until 1997.
  Fact 2.2: In 1997, the film rights to Abagnale's book were sold to Spielberg's DreamWorks.
  Fact 2.3: David Fincher was a possible candidate for director before Spielberg decided to direct.
  Fact 2.4: Gore Verbinski was a possible candidate for director before Spielberg decided to direct.
  Fact 2.5: Lasse Hallström was a possible candidate for director before Spielberg decided to direct.
  Fact 2.6: Miloš Forman was a possible candidate for director before Spielberg decided to direct.
  Fact 2.7: Cameron Crowe was a possible candidate for director before Spielberg decided to direct.
  Fact 2.8: Filming took place from February to May 2002.
  Fact 2.9: The film was a financial success.
  Fact 2.10: The film was a critical success.
  Fact 2.11: The film was received positively by both critics and Abagnale.

Retrieved items:
<item 1>
Catch Me If You Can
James Berardinelli observed , `` Catch Me if You Can never takes itself or its subjects too seriously , and contains more genuinely funny material than about 90
% of the so - called ' comedies ' found in multiplexes these days '' . In addition Berardinelli praised John Williams ' film score , which he felt was `` more
intimate and jazzy than his usual material , evoking ( intentionally ) Henry Mancini '' . Peter Travers was one of few who gave the film a negative review .
Travers considered Catch Me if You Can to be `` bogged down over 140 minutes . A film that took off like a hare on speed ends like a winded tortoise . '' At the
75th Academy Awards , Christopher Walken and John Williams were nominated for Best Supporting Actor and Best Original Score . Walken won the same category at
the 56th British Academy Film Awards , while Williams , costume designer Mary Zophres and screenwriter Jeff Nathanson received nominations . DiCaprio was
nominated for the Golden Globe Award for Best Actor in a Motion Picture -- Drama . Williams also earned a Grammy Award nomination .
</item 1>

<item 2>
Catch Me If You Can
Contents ( hide ) 1 Plot 2 Cast 3 Production 3.1 Development 3.2 Casting 3.3 Filming 4 Music 5 Historical accuracy 6 Themes 7 Release 7.1 Box office 7.2
Critical response 7.3 Home media 8 Musical adaptation 9 See also 10 References 11 External links Plot ( edit ) In 1963 , teenaged Frank Abagnale lives in New
Rochelle , New York with his father Frank Abagnale , Sr. , and French mother Paula . When Frank Sr. is denied a business loan at Chase Manhattan Bank due to
unknown difficulties with the IRS , the family is forced to move from their large home to a small apartment . Paula carries on an affair with Jack , a friend of
her husband . Meanwhile , Frank poses as a substitute teacher in his French class . Frank 's parents file for divorce , and Frank runs away . When he runs out
of money , he begins relying on confidence scams to get by . Soon , Frank 's cons increase and he even impersonates an airline pilot .
</item 2>

<item 3>
Catch Me If You Can
The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan
American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI
eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen ,
and Nathalie Baye in supporting roles . Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book
were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for
director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received
positively by both critics and Abagnale .
</item 3>

<item 4>
Catch Me If You Can
Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and
Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' .
Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for
bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its
European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre -
Dame - des - Victoires . Filming ended on May 12 in Montreal . Music ( edit ) Main article : Catch Me If You Can ( soundtrack ) The film 's soundtrack was
released on December 10 , 2002 by DreamWorks Records . The original score was composed and conducted by John Williams .
</item 4>

<item 5>
Catch Me If You Can
Spielberg also wanted to create a film that sympathized with a crook . He explained , `` Frank was a 21st century genius working within the innocence of the mid
' 60s , when people were more trusting than they are now . I do n't think this is the kind of movie where somebody could say , ' I have a career plan . ' ''
Release ( edit ) `` I know that Hollywood has made a number of changes to the story , but I am honored that Steven Spielberg , Leonardo DiCaprio and Tom Hanks
participated in the making of the movie inspired by my life . It is important to understand that it is just a movie , not a biographical documentary . '' --
Frank Abagnale 's reaction to the film Game Show Network aired the 1977 episode of the television game show To Tell the Truth that featured Frank Abagnale .
Segments were shown on December 29 , 2002 and January 1 , 2003 as promotion .
</item 5>

<item 6>
Catch Me If You Can
Jump up ^ Mick LaSalle ( December 25 , 2002 ) . `` Holiday Movies '' . San Francisco Chronicle . Retrieved July 3 , 2008 . Jump up ^ Stephen Hunter ( December
25 , 2002 ) . `` A Merry Chase '' . The Washington Post . Retrieved July 3 , 2008 . Jump up ^ Berardinelli , James . `` Catch Me If You Can '' . ReelViews.net .
Retrieved July 3 , 2008 . Jump up ^ Travers , Peter ( January 2 , 2003 ) . `` Catch Me If You Can '' . Rolling Stone . Archived from the original on April 19 ,
2008 . Retrieved July 3 , 2008 . Jump up ^ `` 74th Academy Awards '' . Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` 56th BAFTA Awards '' .
Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` Golden Globes : 2003 '' . Internet Movie Database .
</item 6>

<item 7>
Catch Me If You Can
On the following Monday , Carl is nervous that Frank has not yet arrived at work . However , Frank eventually arrives and they discuss their next case . The
ending credits reveal that Frank has been happily married for 26 years , has three sons , lives in the Midwest , is still good friends with Carl , has caught
some of the world 's most elusive money forgers , and earns millions of dollars each year because of his work creating unforgeable checks . Cast ( edit )
Leonardo DiCaprio and the real Frank Abagnale . Leonardo DiCaprio as Frank Abagnale , Jr . Before his 19th birthday , Frank successfully conned millions of
dollars ' worth of checks as a Pan Am pilot , doctor , and Louisiana parish prosecutor . Tom Hanks as Carl Hanratty , an FBI agent who pursues Frank for most of
the film . Hanratty is often teased by other agents who take check fraud as a joke . Hanratty is divorced , and his daughter and ex-wife live in Chicago . In
the end , Carl and Frank become great friends . Christopher Walken as Frank Abagnale , Sr.
</item 7>

<item 8>
Catch Me If You Can
wikipedia.org/w/index.php?title=Catch_Me_If_You_Can&oldid=821436887 '' Categories : 2002 films English - language films 2000s biographical films 2000s crime
drama films Amblin Entertainment films American biographical films American chase films American crime drama films American films Biographical films about
fraudsters Crime films based on actual events Drama films based on actual events DreamWorks Pictures films Films scored by John Williams Films about con artists
Films about identity theft Films based on biographies Films directed by Steven Spielberg Films set in Atlanta Films set in California Films set in Florida Films
set in France Films set in Louisiana Films set in Westchester County , New York Films set in New York City Films set in the 1960s Films shot in California Films
shot in Montreal Films produced by Steven Spielberg True crime films Fraud in fiction Hidden categories : Webarchive template wayback links Use mdy dates from
October 2015 Good articles Wikipedia articles with GND identifiers Talk Contents About Wikipedia Wikiquote বাংলা Български Català Čeština Dansk Deutsch Español
Euskara فارسی Français Galego 한국어
</item 8>

<item 9>
Catch Me If You Can
Williams also earned a Grammy Award nomination . Elements of the film were later parodied in The Simpsons episode `` Catch ' Em If You Can '' . Home media (
edit ) Catch Me If You Can was released on DVD on May 6 , 2003 and on Blu - ray on December 4 , 2012 . Musical adaptation ( edit ) Main article : Catch Me If
You Can ( musical ) A musical adaptation of the same name premiered at the 5th Avenue Theatre in Seattle , Washington in July 2009 , starring Aaron Tveit and
Norbert Leo Butz . It began previews on Broadway at the Neil Simon Theatre on March 11 , 2011 and officially opened April 10 , 2011 . The musical was nominated
for four Tony Awards , including Best Musical . See also ( edit ) The Great Impostor , a 1961 film based on the story of an impostor named Ferdinand Waldo
Demara . The Pretender , a TV series References ( edit ) Jump up ^ `` CATCH ME IF YOU CAN ( 12A ) '' . British Board of Film Classification . December 13 , 2002
.
</item 9>

<item 10>
Catch Me If You Can
British Board of Film Classification . December 13 , 2002 . Retrieved February 13 , 2016 . Jump up ^ Van Luling , Todd ( October 17 , 2014 ) . `` 11 Easter Eggs
You Never Noticed In Your Favorite Movies '' . The Huffington Post . TheHuffingtonPost.com , Inc . Retrieved January 29 , 2015 . ^ Jump up to : Frank Abagnale (
September 3 , 2002 ) . `` Comments '' . Abagnale & Associates . Archived from the original on February 16 , 2009 . Retrieved June 30 , 2008 . ^ Jump up to :
Claude Brodesser ; Dana Harris ( August 21 , 2001 ) . `` D'Works to play ' Catch ' '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Charles Lyons ; Dade
Hayes ( January 8 , 2002 ) . `` D'Works sets play date for pricey ' Catch ' '' . Variety . Retrieved June 29 , 2008 .
</item 10>

<item 11>
Catch Me If You Can
Frank Abagnale , Jr. and Stan Redding . Catch Me If You Can : The Amazing True Story of the Youngest and Most Daring Con Man in the History of Fun and Profit .
( ISBN 0 - 06 - 052971 - 7 ) . External links ( edit ) Wikiquote has quotations related to : Catch Me If You Can Catch Me If You Can on IMDb Catch Me If You Can
at AllMovie Catch Me If You Can at the TCM Movie Database Catch Me If You Can at the American Film Institute Catalog Catch Me If You Can at Box Office Mojo
Catch Me If You Can at Rotten Tomatoes Catch Me If You Can at Metacritic An Interview with Leonardo DiCaprio - Movies Feature at IGN Official website for Catch
Me If You Can the musical ( hide ) Steven Spielberg Filmography Awards and nominations Films directed Firelight ( 1964 ) Slipstream ( 1967 ) Amblin ' ( 1968 )
Night Gallery ( `` Eyes '' segment , 1969 ) L.A.
</item 11>

<item 12>
Catch Me If You Can
Broadway - Aimed `` Catch Me If You Can Ends Seattle Premiere Run Aug. 16 '' Archived August 19 , 2009 , at the Wayback Machine ... Playbill . August 16 , 2009
. Retrieved 2011 - 11 - 17 . Jump up ^ `` CATCH ME IF YOU CAN to Open on Broadway April 10 ; Previews March 7 , 2011 '' . BroadwayWorld.com . Retrieved October
17 , 2011 . Jump up ^ `` Catch Me If You Can Books Broadway 's Neil Simon Theatre '' Archived September 26 , 2013 , at the Wayback Machine ... Playbill .
Retrieved October 17 , 2011 . Jump up ^ `` 2011 Tony Nominations Announced ; Book of Mormon Earns 14 Nominations '' Archived September 14 , 2011 , at the
Wayback Machine ... Playbill . Retrieved October 17 , 2011 . Frank Abagnale , Jr. and Stan Redding .
</item 12>

<item 13>
Catch Me If You Can
Jump up ^ Josef Adalian ( December 10 , 2002 ) . `` Inside Move : Net game for movie link '' . Variety . Retrieved June 30 , 2008 . Jump up ^ `` H'w 'd plays '
Catch ' '' . Variety . December 18 , 2002 . Retrieved June 30 , 2008 . Jump up ^ `` Catch Me If You Can ( 2002 ) '' . Box Office Mojo . Internet Movie Database
. Retrieved June 29 , 2008 . Jump up ^ `` 2002 Yearly Box Office Results '' . Box Office Mojo . Internet Movie Database . Retrieved June 29 , 2008 . Jump up ^
`` Catch Me If You Can '' . Rotten Tomatoes . Flixter . Retrieved June 29 , 2008 . Jump up ^ Ebert , Roger . `` Catch Me If You Can '' . Chicago Sun - Times .
Retrieved July 3 , 2008 . Jump up ^ Mick LaSalle ( December 25 , 2002 ) .
</item 13>

<item 14>
Catch Me If You Can
By April 2000 , David Fincher was attached to direct over the course of a few months , but dropped out in favor of Panic Room . In July 2000 , Leonardo DiCaprio
had entered discussions to star , with Gore Verbinski to direct . Steven Spielberg signed on as producer , and filming was set to begin in March 2001 . Casting
( edit ) Verbinski cast James Gandolfini as Carl Hanratty , Ed Harris as Frank Abagnale , Sr. , and Chloë Sevigny as Brenda Strong . Verbinski dropped out
because of DiCaprio 's commitment on Gangs of New York . Lasse Hallström was in negotiations to direct by May 2001 , but dropped out in July 2001 . At this
stage Harris and Sevigny left the film , but Gandolfini was still attached . Spielberg , co-founder of DreamWorks , offered the job of director to Miloš Forman
, and considered hiring Cameron Crowe .
</item 14>

<item 15>
Catch Me If You Can
Variety . Retrieved June 29 , 2008 . Jump up ^ Dan Cox ( December 15 , 1997 ) . `` TV vet Kemp prepping pix at U , UA , D'Works '' . Variety . Retrieved June 29
, 2008 . Jump up ^ Michael Fleming ( April 4 , 2000 ) . `` ' Noon ' strikes twice at Spyglass for 3 scribes '' . Variety . Retrieved June 29 , 2008 . Jump up ^
Claude Brodesser ; Charles Lyons ( July 31 , 2000 ) . `` DiCaprio plays ' Catch ' '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Michael Fleming ( August
22 , 2000 ) . `` Fox rocks with Mamas & Papas pic '' . Variety . Retrieved June 30 , 2008 . ^ Jump up to : Michael Fleming ( July 30 , 2001 ) . `` Dish :
Billionaire Reveres films '' . Variety . Retrieved June 30 , 2008 .
</item 15>

<item 16>
Catch Me If You Can
Jump up ^ Brian Linder ( May 2 , 2002 ) . `` Spielly Update : ' Report ' , ' Catch Me ' '' . IGN . Retrieved July 1 , 2008 . Jump up ^ Army Archerd ( May 14 ,
2002 ) . `` ' Sierra Madre ' inspires ' Spider - Man ' helmer '' . Variety . Retrieved July 1 , 2008 . ^ Jump up to : Stax ( November 15 , 2001 ) . `` The Man
Behind ' Catch Me If You Can ' '' . IGN . Retrieved July 1 , 2008 . ^ Jump up to : Steve Head ( December 17 , 2002 ) . `` An Interview with Steven Spielberg ''
. IGN . Retrieved June 30 , 2008 . Jump up ^ Claude Brodesser ( August 28 , 2001 ) . `` D'Works tracking top cop for Catch '' . Variety . Retrieved June 30 ,
2008 . Jump up ^ Josef Adalian ( December 10 , 2002 ) .
</item 16>

<item 17>
Catch Me If You Can
Variety . Retrieved June 30 , 2008 . Jump up ^ Claude Brodesser ; Dana Harris ( November 6 , 2000 ) . `` Inside Move : DiCaprio misses ' Catch ' '' . Variety .
Retrieved June 30 , 2008 . ^ Jump up to : Stax ( July 6 , 2001 ) . `` Another ' Catch ' for Leo 's Next Flick '' . IGN . Retrieved July 1 , 2008 . Jump up ^
Michael Fleming ( March 15 , 2001 ) . `` Beresford goes home again ; ' Project ' pulled '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Charles Lyons ; Dana
Harris ( May 22 , 2001 ) . `` Hallstrom plays ' Catch ' '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Claude Brodesser ; Cathy Dunkley ( August 5 , 2001 )
. `` IEG , DiCaprio ' Gang ' up '' . Variety .
</item 17>

<item 18>
Catch Me If You Can
Jump up ^ `` Golden Globes : 2003 '' . Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` Grammy Awards : 2003 '' . Internet Movie Database .
Retrieved July 3 , 2008 . Jump up ^ Matthew Nastuk , Ian Maxtone - Graham ( 2004 - 04 - 25 ) . `` Catch ' Em if You Can '' . The Simpsons . Season 15 . Episode
331 . Fox Broadcasting Company . Jump up ^ `` Catch Me If You Can -- Box Office Data , DVD Sales , Movie News , Cast Information '' . The Numbers . Retrieved
January 8 , 2013 . Jump up ^ Perkis , Ed ( December 4 , 2012 ) . `` Catch Me If You Can ( Blu - ray ) DVD Review '' . CinemaBlend.com . Retrieved January 8 ,
2013 . Jump up ^ Hetrick , Adam . Broadway - Aimed `` Catch Me If You Can Ends Seattle Premiere Run Aug.
</item 18>

<item 19>
Catch Me If You Can
Catch Me If You Can - wikipedia Catch Me If You Can Jump to : navigation , search This article is about the 2002 film . For other uses , see Catch Me If You Can
( disambiguation ) . Catch Me If You Can Theatrical release poster Directed by Steven Spielberg Produced by Steven Spielberg Walter F. Parkes Screenplay by Jeff
Nathanson Based on Catch Me If You Can by Frank Abagnale and Stan Redding Starring Leonardo DiCaprio Tom Hanks Music by John Williams Cinematography Janusz
Kamiński Edited by Michael Kahn Production company Amblin Entertainment Parkes / MacDonald Productions Distributed by DreamWorks Pictures Release date December
25 , 2002 ( 2002 - 12 - 25 ) Running time 141 minutes Country United States Language English Budget $52 million Box office $352.1 million Catch Me If You Can is
a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson .
</item 19>

<item 20>
Catch Me If You Can
The marketing department was careful to market the film as `` inspired by a true story '' in order to avoid controversy similar to that surrounding A Beautiful
Mind ( 2001 ) and The Hurricane ( 1999 ) , both of which deviated from history . The premiere took place at Westwood , Los Angeles , California on December 18 ,
2002 . Box Office ( edit ) Catch Me If You Can was released on December 25 , 2002 , earning slightly above $30 million in 3,225 theaters during its opening
weekend . The film went on to gross $164.6 million in North America and $187.5 million in foreign countries , coming at a worldwide total of $352.1 million .
The film was a financial success , recouping the $52 million budget six times over . Catch Me If You Can was the eleventh highest - grossing film of 2002 .
Minority Report ( also directed by Spielberg ) was tenth highest . Critical response ( edit ) On Rotten Tomatoes , the film has a certified fresh rating of 96 %
, based on 197 reviews , with an average rating of 7.9 / 10 .
</item 20>
=== END ITEM id=4c596aee4e5644f3 ===

=== ITEM id=e48323cfae5b20cb ===
Gold sentences and facts:
Sentence 0: The Second Great Awakening occurred in several episodes and over different denominations ; however , the revivals were very similar . As the most effective form of evangelizing during this period , revival meetings cut across geographical boundaries , and the movement quickly spread throughout Kentucky , Tennessee and southern Ohio . Each denomination had assets that allowed it to thrive on the frontier . The Methodists had an efficient organization that depended on itinerant ministers , known as circuit riders , who sought out people in remote frontier locations . The circuit riders came from among the common people , which helped them establish rapport with the frontier families they hoped to convert .
  Fact 0.0: The Second Great Awakening occurred in several episodes.
  Fact 0.1: The Second Great Awakening occurred over different denominations.
  Fact 0.2: The revivals of the Second Great Awakening were very similar to each other.
  Fact 0.3: Revival meetings were the most effective form of evangelizing during this period.
  Fact 0.4: Revival meetings cut across geographical boundaries.
  Fact 0.5: The revival movement quickly spread throughout Kentucky, Tennessee and southern Ohio.
  Fact 0.6: Each denomination had assets that allowed it to thrive on the frontier.
  Fact 0.7: The Methodists had an efficient organization.
  Fact 0.8: The Methodist organization depended on itinerant ministers known as circuit riders.
  Fact 0.9: Circuit riders sought out people in remote frontier locations.
  Fact 0.10: Circuit riders came from among the common people.
  Fact 0.11: Coming from among the common people helped circuit riders establish rapport with the frontier families they hoped to convert.
Sentence 1: The revivals enrolled millions of new members in existing evangelical denominations and led to the formation of new denominations . Many converts believed that the Awakening heralded a new millennial age . The Second Great Awakening stimulated the establishment of many reform movements designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ .
  Fact 1.0: The revivals enrolled millions of new members in existing evangelical denominations.
  Fact 1.1: The revivals led to the formation of new denominations.
  Fact 1.2: Many converts believed that the Awakening heralded a new millennial age.
  Fact 1.3: The Second Great Awakening stimulated the establishment of many reform movements.
  Fact 1.4: The reform movements were designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ.
Sentence 2: In the newly settled frontier regions , the revival was implemented through camp meetings . These often provided the first encounter for some settlers with organized religion , and they were important as social venues . The camp meeting was a religious service of several days ' length with preachers . Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship . The sheer exhilaration of participating in a religious revival with crowds of hundreds and perhaps thousands of people inspired the dancing , shouting , and singing associated with these events . The revivals followed an arc of great emotional power , with an emphasis of the individual 's sins and need to turn to Christ , restored by a sense of personal salvation . Upon their return home , most converts joined or created small local churches , which grew rapidly . The Second Great Awakening marked a religious transition in society in America . Many Americans from the Calvinist sect emphasized man 's inability to save themselves and that their only way to be saved was from grace from God .
  Fact 2.0: In the newly settled frontier regions, the revival was implemented through camp meetings.
  Fact 2.1: Camp meetings often provided the first encounter for some settlers with organized religion.
  Fact 2.2: Camp meetings were important as social venues.
  Fact 2.3: A camp meeting was a religious service of several days' length with preachers.
  Fact 2.4: Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship.
  Fact 2.5: Participating in a religious revival with crowds of hundreds and perhaps thousands of people was sheer exhilaration.
  Fact 2.6: That exhilaration inspired the dancing, shouting, and singing associated with camp meeting events.
  Fact 2.7: The revivals followed an arc of great emotional power.
  Fact 2.8: The revivals emphasized the individual's sins and need to turn to Christ.
  Fact 2.9: The revivals were restored by a sense of personal salvation.
  Fact 2.10: Upon their return home, most converts joined or created small local churches.
  Fact 2.11: The small local churches grew rapidly.
  Fact 2.12: The Second Great Awakening marked a religious transition in society in America.
  Fact 2.13: Many Americans from the Calvinist sect emphasized man's inability to save themselves.
  Fact 2.14: Many Americans from the Calvinist sect emphasized that their only way to be saved was by grace from God.

Retrieved items:
<item 1>
Second Great Awakening
Contents ( hide ) 1 Spread of revivals 1.1 Background 1.2 Theology 1.3 Burned - over district 1.4 West and Tidewater South 1.5 West 1.6 Church membership soars
2 Subgroups 2.1 Adventism 2.2 Holiness movement 2.3 Restoration Movement 3 Culture and society 4 Slaves and free Africans 5 Women 6 Prominent figures 7
Political implications 8 See also 9 References 10 Further reading 10.1 Historiography Spread of revivals ( edit ) Part of a series on Baptists Background ( show
) Christianity Protestantism Puritanism Anabaptism Doctrine ( show ) Priesthood of all believers Individual soul liberty Separation of church and state Sola
scriptura Congregationalism Ordinances Offices Confessions Key figures ( show ) John Smyth Thomas Helwys Roger Williams John Clarke John Bunyan Shubal Stearns
Andrew Fuller Charles Spurgeon D.N. Jackson James Robinson Graves William Bullein Johnson William Carey Luther Rice Martin Luther King Jr .
</item 1>

<item 2>
Second Great Awakening
While Protestant religion had previously played an important role on the American political scene , the Second Great Awakening strengthened the role it would
play . See also ( edit ) Baptist portal Methodism portal Calvinism portal Seventh - day Adventist Church portal Latter Day Saints portal LDS Church portal
Advent Christian Church Christian revival Christianity in the 19th century The Church of Jesus Christ of Latter - day Saints Cumberland Presbyterian Church
Ethnocultural politics in the United States Holiness movement Restoration Movement Seventh - day Adventist Church References ( edit ) ^ Jump up to : Timothy L.
Smith , Revivalism and Social Reform : American Protestantism on the Eve of the Civil War ( 1957 ) . Jump up ^ Heyrman , Christine Leigh . `` The First Great
Awakening '' . Divining America , TeacherServe . National Humanities Center . Jump up ^ Henry B. Clark ( 1982 ) . Freedom of Religion in America : Historical
Roots , Philosophical Concepts , Contemporary Problems . Transaction Publishers . p. 16 . ^ Jump up to : Nancy Cott , `` Young Women in the Second Great
Awakening in New England , '' Feminist Studies , ( 1975 ) , 3 # 1 p.
</item 2>

<item 3>
Second Great Awakening
The Second Great Awakening served as an `` organizing process '' that created `` a religious and educational infrastructure '' across the western frontier that
encompassed social networks , a religious journalism that provided mass communication , and church - related colleges . Publication and education societies
promoted Christian education ; most notable among them was the American Bible Society , founded in 1816 . Women made up a large part of these voluntary
societies . The Female Missionary Society and the Maternal Association , both active in Utica , NY , were highly organized and financially sophisticated women
's organizations responsible for many of the evangelical converts of the New York frontier . There were also societies that broadened their focus from
traditional religious concerns to larger societal ones . These organizations were primarily sponsored by affluent women . They did not stem entirely from the
Second Great Awakening , but the revivalist doctrine and the expectation that one 's conversion would lead to personal action accelerated the role of women 's
social benevolence work . Social activism influenced abolition groups and supporters of the Temperance movement . They began efforts to reform prisons and care
for the handicapped and mentally ill . They believed in the perfectibility of people and were highly moralistic in their endeavors .
</item 3>

<item 4>
Second Great Awakening
The influence of the Awakening continued in the form of more secular movements . In the midst of shifts in theology and church polity , American Christians
began progressive movements to reform society during this period . Known commonly as antebellum reform , this phenomenon included reforms in against the
consumption of alcohol , for women 's rights and abolition of slavery , and a multitude of other issues faced by society . The religious enthusiasm of the
Second Great Awakening was echoed by the new political enthusiasm of the Second Party System . More active participation in politics by more segments of the
population brought religious and moral issues into the political sphere . The spirit of evangelical humanitarian reforms was carried on in the antebellum Whig
party . Historians stress the understanding common among participants of reform as being a part of God 's plan . As a result , local churches saw their roles in
society in purifying the world through the individuals to whom they could bring salvation , and through changes in the law and the creation of institutions .
Interest in transforming the world was applied to mainstream political action , as temperance activists , antislavery advocates , and proponents of other
variations of reform sought to implement their beliefs into national politics .
</item 4>

<item 5>
Second Great Awakening
the Second reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skepticism , deism , and
rationalism left over from the Enlightenment . At about the same time , similar movements flourished in Europe . Pietism was sweeping German countries .
Evangelicalism was waxing strong in England . The Second Great Awakening occurred in several episodes and over different denominations ; however , the revivals
were very similar . As the most effective form of evangelizing during this period , revival meetings cut across geographical boundaries , and the movement
quickly spread throughout Kentucky , Tennessee and southern Ohio . Each denomination had assets that allowed it to thrive on the frontier . The Methodists had
an efficient organization that depended on itinerant ministers , known as circuit riders , who sought out people in remote frontier locations . The circuit
riders came from among the common people , which helped them establish rapport with the frontier families they hoped to convert . Theology ( edit ) Main article
: Postmillennialism Postmillennialism theology dominated American Protestantism in the first half of the 19th century .
</item 5>

<item 6>
Second Great Awakening
Second Great Awakening - wikipedia Second Great Awakening Jump to : navigation , search An engraving of a Methodist camp meeting in 1819 ( Library of Congress )
. Great Awakening First ( c. 1730 -- 1755 ) Second ( c. 1790 -- 1840 ) Third ( c. 1855 -- 1900 ) Fourth ( c. 1960 -- 1980 ) The Second Great Awakening was a
Protestant religious revival during the early 19th century in the United States . The movement began around 1790 , gained momentum by 1800 and , after 1820 ,
membership rose rapidly among Baptist and Methodist congregations whose preachers led the movement . It was past its peak by the late 1850s . The Second Great
Awakening reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skeptical rationalism and deism of
the Enlightenment . The revivals enrolled millions of new members in existing evangelical denominations and led to the formation of new denominations . Many
converts believed that the Awakening heralded a new millennial age .
</item 6>

<item 7>
Second Great Awakening
a re-emphasis on Wesleyan teachings on sanctification emerged during the Second Great Awakening , leading to a distinction between Mainline Methodism and
Holiness churches . Restoration movement ( edit ) Main article : Restoration Movement See also : Restorationism The idea of restoring a `` primitive '' form of
Christianity grew in popularity in the U.S. after the American Revolution . This desire to restore a purer form of Christianity without an elaborate hierarchy
contributed to the development of many groups during the Second Great Awakening , including the Mormons , Baptists and Shakers . Several factors made the
restoration sentiment particularly appealing during this time period : To immigrants in the early 19th century , the land in the United States seemed pristine ,
edenic and undefiled -- `` the perfect place to recover pure , uncorrupted and original Christianity '' -- and the tradition - bound European churches seemed
out of place in this new setting . A primitive faith based on the Bible alone promised a way to sidestep the competing claims of the many denominations
available and for congregations to find assurance of being right without the security of an established national church . The Restoration Movement began during
, and was greatly influenced by , the Second Great Awakening .
</item 7>

<item 8>
Second Great Awakening
The Restoration Movement began during , and was greatly influenced by , the Second Great Awakening . While the leaders of one of the two primary groups making
up this movement , Thomas Campbell and Alexander Campbell , resisted what they saw as the spiritual manipulation of the camp meetings , the revivals contributed
to the development of the other major branch , led by Barton W. Stone . The Southern phase of the Awakening `` was an important matrix of Barton Stone 's reform
movement '' and shaped the evangelistic techniques used by both Stone and the Campbells . Culture and society ( edit ) Efforts to apply Christian teaching to
the resolution of social problems presaged the Social Gospel of the late 19th century . Converts were taught that to achieve salvation they needed not just to
repent personal sin but also work for the moral perfection of society , which meant eradicating sin in all its forms . Thus , evangelical converts were leading
figures in a variety of 19th century reform movements . Congregationalists set up missionary societies to evangelize the western territory of the northern tier
. Members of these groups acted as apostles for the faith , and also as educators and exponents of northeastern urban culture .
</item 8>

<item 9>
Second Great Awakening
West ( edit ) Main article : Revival of 1800 In the newly settled frontier regions , the revival was implemented through camp meetings . These often provided
the first encounter for some settlers with organized religion , and they were important as social venues . The camp meeting was a religious service of several
days ' length with preachers . Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship . The sheer exhilaration of
participating in a religious revival with crowds of hundreds and perhaps thousands of people inspired the dancing , shouting , and singing associated with these
events . The revivals followed an arc of great emotional power , with an emphasis of the individual 's sins and need to turn to Christ , restored by a sense of
personal salvation . Upon their return home , most converts joined or created small local churches , which grew rapidly . The Second Great Awakening marked a
religious transition in society in America . Many Americans from the Calvinist sect emphasized man 's inability to save themselves and that their only way to be
saved was from grace from God . The Revival of 1800 in Logan County , Kentucky , began as a traditional Presbyterian sacramental occasion .
</item 9>

<item 10>
Second Great Awakening
Many converts believed that the Awakening heralded a new millennial age . The Second Great Awakening stimulated the establishment of many reform movements
designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ . Historians named the Second Great Awakening in the context of the
First Great Awakening of the 1730s and 1740s and of the Third Great Awakening of the late 1850s to early 1900s . These revivals were part of a much larger
Romantic religious movement that was sweeping across Europe at the time , mainly throughout England , Scotland , and Germany .
</item 10>
=== END ITEM id=e48323cfae5b20cb ===

=== ITEM id=1725c4fc6eccb6b2 ===
Gold sentences and facts:
Sentence 0: Islami Somaz Bank Limited Al - Arafah Islami Bank Limited EXIM Bank Limited First Security Islami Bank Limited ICB Islamic Bank Limited Islami Bank Bangladesh Limited Shahjalal Islami Bank Limited Social Islami Bank Limited Union Bank Limited
  Fact 0.0: Islami Somaz Bank Limited is listed as a bank.
  Fact 0.1: Al - Arafah Islami Bank Limited is listed as a bank.
  Fact 0.2: EXIM Bank Limited is listed as a bank.
  Fact 0.3: First Security Islami Bank Limited is listed as a bank.
  Fact 0.4: ICB Islamic Bank Limited is listed as a bank.
  Fact 0.5: Islami Bank Bangladesh Limited is listed as a bank.
  Fact 0.6: Shahjalal Islami Bank Limited is listed as a bank.
  Fact 0.7: Social Islami Bank Limited is listed as a bank.
  Fact 0.8: Union Bank Limited is listed as a bank.

Retrieved items:
<item 1>
List of banks in Bangladesh
A Commercial Bank of Ceylon PLC Habib Bank Limited National Bank of Pakistan Standard Chartered Bank State Bank of India Punjab National Bank Woori Bank HSBC
Non-scheduled banks ( edit ) Non-Scheduled Banks are licensed only for specific functions and objectives , and do not offer the same range of services as
scheduled banks . Ansar VDP Unnayan Bank Karmashangosthan Bank Probashi Kollyan Bank Grameen Bank Jubilee Bank Palli Sanchay Bank Non Bank Financial
Institutions ( edit ) Investment Corporation of Bangladesh Agrani SME Financing Company Limited Bangladesh Finance and Investment Company Limited Bangladesh
Industrial Finance Company Limited Bangladesh Infrastructure Finance Fund Limited Bay Leasing and Investment Limited CAPM Venture Capital and Finance Limited
Delta Brac Housing Finance Corporation Limited Far - east Finance & Investment Limited FAS Finance & Investment Limited First Finance Limited GSP Finance
Company ( Bangladesh ) Limited Hajj Finance Company Limited IDLC Finance Limited Industrial and Infrastructure Development Finance Company Limited IPDC Finance
Limited Infrastructure Development Company Limited International Leasing and Financial Services Limited Islamic Finance and Investment Limited LankaBangla
Finance Limited Meridian Finance and Investment Limited MIDAS Financing Limited National Finance Limited National Housing Finance and Investments Limited People
's Leasing and Financial Services Limited Phoenix Finance
</item 1>

<item 2>
List of banks in Bangladesh
Central Bank of Bangladesh . Retrieved 7 February 2018 . ( hide ) List of banks in Asia Sovereign states Afghanistan Armenia Azerbaijan Bahrain Bangladesh
Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq Israel Japan Jordan Kazakhstan North Korea South Korea
Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan
Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited recognition Abkhazia Artsakh Northern Cyprus Palestine South
Ossetia Taiwan Dependencies and other territories British Indian Ocean Territory Christmas Island Cocos ( Keeling ) Islands Hong Kong Macau Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_banks_in_Bangladesh&oldid=832850714 '' Categories : Lists of companies of Bangladesh Lists of banks by
country Banks of Bangladesh Lists of banks Talk Contents About Wikipedia বাংলা Edit links This page was last edited on 28 March 2018 , at 10 : 02 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 2>

<item 3>
Bond (finance)
dollar - denominated bond issued by a non-U.S. entity outside the U.S Baklava bond , a bond denominated in Turkish Lira and issued by a domestic or foreign
entity in the Turkish market Yankee bond , a US dollar - denominated bond issued by a non-US entity in the US market Kangaroo bond , an Australian dollar -
denominated bond issued by a non-Australian entity in the Australian market Maple bond , a Canadian dollar - denominated bond issued by a non-Canadian entity in
the Canadian market Masala bonds an Indian rupee denominated bond issued outside India . Samurai bond , a Japanese yen - denominated bond issued by a
non-Japanese entity in the Japanese market Uridashi bond , a non-yen - denominated bond sold to Japanese retail investors . Shibosai Bond , a private placement
bond in the Japanese market with distribution limited to institutions and banks . Shogun bond , a non-yen - denominated bond issued in Japan by a non-Japanese
institution or government Bulldog bond , a pound sterling - denominated bond issued in London by a foreign institution or government .
</item 3>

<item 4>
Economy of India
The total bank deposits increased from ₹ 59.1 billion ( US $910 million ) in 1970 -- 71 to ₹ 38,309.22 billion ( US $590 billion ) in 2008 -- 09 . Despite an
increase of rural branches -- from 1,860 or 22 % of the total in 1969 to 30,590 or 42 % in 2007 -- only 32,270 of 500,000 villages are served by a scheduled
bank . India 's gross domestic savings in 2006 -- 07 as a percentage of GDP stood at a high 32.8 % . More than half of personal savings are invested in physical
assets such as land , houses , cattle , and gold . The government - owned public - sector banks hold over 75 % of total assets of the banking industry , with
the private and foreign banks holding 18.2 % and 6.5 % respectively . Since liberalisation , the government has approved significant banking reforms .
</item 4>

<item 5>
United Kingdom corporation tax
Retrieved 13 April 2007 Jump up ^ Finance Act 1993 ( c. 34 ) , HMSO , ISBN 0 - 10 - 543493 - 0 Retrieved on 9 May 2007 Jump up ^ Finance Act 1994 , HMSO , ISBN
0 - 10 - 540994 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1996 , HMSO , ISBN 0 - 10 - 540896 - 4 Retrieved on 9 May 2007 Jump up ^ Finance Act 1997 ,
HMSO , ISBN 0 - 10 - 541697 - 5 Retrieved on 9 May 2007 ^ Jump up to : Finance Act 1998 , HMSO , ISBN 0 - 10 - 543698 - 4 Retrieved on 9 May 2007 Jump up ^
Company Taxation Manual CTM40750 -- Particular bodies : Lloyd 's underwriting agents , HMRC .
</item 5>

<item 6>
Toyota
2000s ( edit ) In 2001 , Toyota 's Toyo Trust and Banking merged with two other banks to form UFJ Bank , which was accused of corruption by Japan 's government
for making bad loans to alleged Yakuza crime syndicates with executives accused of blocking Financial Service Agency inspections . The UFJ was listed among
Fortune Magazine 's largest money - losing corporations in the world , with Toyota 's chairman serving as a director . At the time , the UFJ was one of the
largest shareholders of Toyota . As a result of Japan 's banking crisis , UFJ merged with the Bank of Tokyo - Mitsubishi to become the Mitsubishi UFJ Financial
Group . In 2002 , Toyota managed to enter a Formula One works team and establish joint ventures with French motoring companies Citroën and Peugeot a year after
Toyota started producing cars in France . Toyota ranked eighth on Forbes 2000 list of the world 's leading companies for the year 2005 but slid to 55 for 2011 .
The company was number one in global automobile sales for the first quarter of 2008 .
</item 6>

<item 7>
Public holidays in the United States
Federally regulated agencies : banks and financial institutions ( edit ) U.S. banks generally observe the federal holidays because of their reliance on the U.S.
Federal Reserve for certain activities such as wire transfers and Automated Clearing House ( ACH ) transactions . For example , JP Morgan Chase observes all
federal holidays except Columbus Day , while U.S. Bank observes all of them . The New York Stock Exchange also closely follows the federal holidays except for
Columbus Day . However , the agency also has extra holidays on the day before Independence Day and Good Friday . Legal holidays by States and political
divisions of the United States ( edit ) See also : Category : State holidays in the United States and Category : Public holidays in territories of the United
States Not to be confused with tax holidays In general , most state governments observe the same holidays that the federal government observes . However , while
that is true for most states , every state includes and omits holidays to fit the culture relevant to its population . Holiday Number of U.S.
</item 7>

<item 8>
Bar examination
Criminal law , employment law , constitution law , administrative law , and tax law . Civil procedure law , bankruptcy and business reorganization law , and the
system of the court of justice . And Criminal procedure law , human rights , and law on the evidence . Each part has 10 essay questions . The pass mark is 50 .
The parts 1 - 2 are usually taken in October and the rest are usually taken in March . One does not need to pass all four parts in one year . After passing all
the written exams , there is an oral exam . Around 10,000 bar students sit the exam each year . In 2013 , 1,231 students were called to the bar , 111 of whom
did it in only one year . Quite confusingly with international norms , students called to the bar are referred to as netibandit ( เนติบัณฑิต ) , which gets
translated into English as Barrister - at - Law . The Thai legal profession , however , is a fused one and those with lawyer licenses are able to practice both
as barristers and solicitors in the British / Commonwealth sense .
</item 8>

<item 9>
List of banks in Bangladesh
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Agriculture in India
Reserve Bank of India Governors India Government Mint Financial services Banking Banks Insurance Bombay Stock Exchange National Stock Exchange Multi Commodity
Exchange Bullion Black money Stock exchanges History Economic development Economic liberalisation Licence Raj Green revolution Government initiatives Numbering
system People Billionaires Businesspeople Demography Income Poverty Labour law Pensions EPFO NPS PPF States Andhra Pradesh Assam Bihar Delhi Goa Gujarat Haryana
Himachal Pradesh Jammu and Kashmir Karnataka Kerala Madhya Pradesh Maharashtra Mizoram Odisha Punjab Rajasthan Tamil Nadu Telangana Uttarakhand Uttar Pradesh
West Bengal Sectors Agriculture Livestock Fishing Automotive Defence Construction Education Energy Nuclear Solar Wind Entertainment Forestry Gambling Healthcare
Information technology Media Cinema Television Printing Mining Coal Iron and Steel Pharmaceuticals Retail Science and technology Biotechnology
Telecommunications Textiles Tourism Transport Aviation Civil Ports Rail Utilities Electricity Water Commons Wikiquotes Agriculture in Asia Sovereign states
Afghanistan Armenia Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq
Israel Japan Jordan Kazakhstan North Korea South Korea Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar
Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited
recognition Abkhazia
</item 10>

<item 11>
List of banks in Bangladesh
Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited . Basic Bank Limited Private Commercial Banks ( edit ) AB Bank Limited Bangladesh
Commerce Bank Limited Bank Asia Limited Bengal Bank Limited BRAC Bank Limited City Bank Limited Dhaka Bank Limited Dutch - Bangla Bank Limited Eastern Bank
Limited IFIC Bank Limited Jamuna Bank Limited Meghna Bank Limited Mercantile Bank Limited Midland Bank Modhumoti Bank Limited Mutual Trust Bank Limited National
Bank Limited National Credit & Commerce Bank Limited NRB Bank Limited NRB Commercial Bank Limited One Bank Limited Premier Bank Limited Prime Bank Limited
Pubali Bank Limited South Bangla Agriculture & Commerce Bank Limited Southeast Bank Limited Standard Bank Limited The Farmers Bank Limited Trust Bank Limited
United Commercial Bank Limited Uttara Bank Limited Shimanto Bank Ltd Islamic Commercial Private Banks ( edit ) Islami Somaz Bank Limited Al - Arafah Islami Bank
Limited EXIM Bank Limited First Security Islami Bank Limited ICB Islamic Bank Limited Islami Bank Bangladesh Limited Shahjalal Islami Bank Limited Social Islami
Bank Limited Union Bank Limited Foreign Commercial Banks ( edit ) Bank Al - Falah Limited Citibank N.
</item 11>

<item 12>
List of banks in Bangladesh
List of banks in Bangladesh - wikipedia List of banks in Bangladesh Jump to : navigation , search The banking sector in Bangladesh consists of several types of
institution : Contents ( hide ) 1 Central bank 2 Scheduled Banks 3 State Owned Banks 4 Private Commercial Banks 5 Islamic Commercial Private Banks 6 Foreign
Commercial Banks 7 Non-Scheduled Banks 8 Non Bank Financial Institutions 9 Specialized Financial Institutions ( Semi Formal Sector ) 10 References Central Bank
( edit ) Bangladesh Bank is the central bank of Bangladesh and the chief regulatory authority in the banking sector . Pursuant to Bangladesh Bank Order , 1972
the Government of Bangladesh reorganized the Dhaka Branch of the State Bank of Pakistan as the central bank of the country , and named it Bangladesh Bank with
retrospective effect from 16 December 1971 . Scheduled banks ( edit ) Secheduled Banks are licensed under the Bank Company Act , 1991 ( Amended up to 2013 ) .
State Owned Banks ( edit ) Sonali Bank Ltd . Janata Bank Ltd . Agrani Bank Ltd . Rupali Bank Ltd . Bangladesh Krishi Bank Bangladesh Development Bank Limited .
</item 12>

<item 13>
Economy of India
The Indian money market is classified into the organised sector , comprising private , public and foreign - owned commercial banks and cooperative banks ,
together known as ' scheduled banks ' ; and the unorganised sector , which includes individual or family - owned indigenous bankers or money lenders and
non-banking financial companies . The unorganised sector and microcredit are preferred over traditional banks in rural and sub-urban areas , especially for
non-productive purposes such as short - term loans for ceremonies . Prime Minister Indira Gandhi nationalised 14 banks in 1969 , followed by six others in 1980
, and made it mandatory for banks to provide 40 % of their net credit to priority sectors including agriculture , small - scale industry , retail trade and
small business , to ensure that the banks fulfilled their social and developmental goals . Since then , the number of bank branches has increased from 8,260 in
1969 to 72,170 in 2007 and the population covered by a branch decreased from 63,800 to 15,000 during the same period .
</item 13>

<item 14>
Bond (finance)
తెలుగు ไทย Türkçe Українська Tiếng Việt Walon 粵語 中文 56 more Edit links This page was last edited on 26 April 2018 , at 21 : 33 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
United Kingdom corporation tax
United Kingdom corporation tax - wikipedia United Kingdom corporation tax Jump to : navigation , search Throughout this article , the unqualified term `` pound
'' and the £ symbol refer to the Pound sterling . UK Corporation Tax Receipts from 1999 - 2016 , both in absolute terms and as % of GDP . Taxation in the United
Kingdom UK Government Departments HM Treasury HM Revenue and Customs UK Government VAT Income tax National Insurance Corporation tax Capital gains tax Motoring
taxes Inheritance tax Stamp duty Insurance Premium Tax Air Passenger Duty PAYE Scottish Government Revenue Scotland Scottish income tax Land and Buildings
Transaction Tax Scottish Landfill Tax Air Departure Tax Welsh Government Welsh Revenue Authority Land Transaction Tax Landfill Disposals Tax Local Government
Council Tax Domestic rates in Northern Ireland Business rates in England Business rates in Wales Business rates in Scotland Business rates in Northern Ireland
In the United Kingdom , corporation tax is a corporate tax levied in the United Kingdom on the profits made by UK - resident companies and on the profits of
entities registered overseas with permanent establishments in the UK . Until 1 April 1965 , companies were taxed at the same income tax rates as individual
taxpayers , with an additional profits tax levied on companies .
</item 15>

<item 16>
United Kingdom corporation tax
Corporate Tax rates for Financial Years 2008 -- 2014 2008 -- 2010 2011 2012 2013 2014 Small profits rate 21 % 20 % 20 % 20 % 20 % Small profits upper limit £
300,000 £ 300,000 £ 300,000 £ 300,000 £ 300,000 Marginal relief limits £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £ 1,500,000 £ 300,001 -- £
1,500,000 £ 300,001 -- £ 1,500,000 Main rate 28 % 26 % 24 % 23 % 21 % Notes : The bands shown on the right hand side are divided by one plus the number of
associates ( usually the only associates a company has are fellow group companies , but the term is more widely defined ) The reduced rates do not apply to
close investment holding companies ( companies controlled by fewer than 5 people ( plus associates ) or by their directors / managers , whose main activity is
the holding of investments ) .
</item 16>

<item 17>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 17>

<item 18>
Bond (finance)
average life Yield curve Yield spread Yield to maturity Z - spread Securitized products Asset - backed security Collateralized debt obligation Collateralized
mortgage obligation Commercial mortgage - backed security Mortgage - backed security Bond options Callable bond Convertible bond Embedded option Exchangeable
bond Extendible bond Puttable bond Institutions Commercial Mortgage Securities Association ( CMSA ) International Capital Market Association ( ICMA ) Securities
Industry and Financial Markets Association ( SIFMA ) Corporate finance and investment banking Capital structure Convertible debt Exchangeable debt Mezzanine
debt Pari passu Preferred equity Second lien debt Senior debt Senior secured debt Shareholder loan Stock Subordinated debt Warrant Transactions ( terms /
conditions ) Equity offerings At - the - market offering Book building Bookrunner Corporate spin - off Equity carve - out Follow - on offering Greenshoe Reverse
Initial public offering Private placement Public offering Rights issue Seasoned equity offering Secondary market offering Underwriting Mergers and acquisitions
Buy side Control premium Demerger Divestment Drag - along right Management due diligence Managerial entrenchment Minority discount Pitch book Pre-emption right
Proxy fight Post-merger integration Sell side Shareholder rights plan Special - purpose entity Special situation Squeeze out Staggered board of directors Stock
swap Super-majority amendment Tag - along right
</item 18>

<item 19>
List of banks in Bangladesh
National Finance Limited National Housing Finance and Investments Limited People 's Leasing and Financial Services Limited Phoenix Finance and Investments
Limited Premier Leasing & Finance Limited Prime Finance & Investment Limited Reliance Finance Limited Saudi - Bangladesh Industrial & Agricultural Investment
Company Limited SEAF Bangladesh Venture Limited The UAE - Bangladesh Investment Company Limited Union Capital Limited United Finance Limited Uttara Finance and
Investments Limited Specialized Financial Institutions ( Semi Formal Sector ) ( edit ) House Building Financial Corporation ( HBFC ) Palli Karma Sahayak
Foundation ( PKSF ) References ( edit ) ^ Jump up to : `` Financial System '' . Central Bank of Bangladesh . Retrieved 9 August 2016 . Jump up ^ `` Relevant
links '' . Central Bank of Bangladesh . Retrieved 7 February 2018 .
</item 19>

<item 20>
Blood type distribution by country
04 % Myanmar 53,507,932 35.7 % 23.8 % 32.7 % 6.95 % 0.3 % 0.2 % 0.3 % 0.05 % Nepal 29,188,100 35.2 % 28.3 % 27.1 % 8.6 % 0.3 % 0.2 % 0.2 % 0.1 % Netherlands
17,033,012 39.5 % 35.0 % 6.7 % 2.5 % 7.5 % 7.0 % 1.3 % 0.5 % New Zealand 4,604,996 38.0 % 32.0 % 9.0 % 3.0 % 9.0 % 6.0 % 2.0 % 1.0 % Nigeria 191,851,411 51.3 %
22.4 % 20.7 % 2.6 % 1.6 % 0.7 % 0.6 % 0.1 % Norway 5,330,986 33.
</item 20>
=== END ITEM id=1725c4fc6eccb6b2 ===
