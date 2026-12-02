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

This file has 4 items.

=== ITEM id=10ba0afef6824434 ===
Gold sentences and facts:
Sentence 0: Lukas Rossi (born December 21, 1976) is a Canadian rock musician and was the winner of the CBS Television reality series "" - a televised audition contest to become lead singer of the hard rock supergroup "Rock Star Supernova".
  Fact 0.0: Lukas Rossi was born on December 21, 1976.
  Fact 0.1: Lukas Rossi is a Canadian rock musician.
  Fact 0.2: Lukas Rossi was the winner of a CBS Television reality series.
  Fact 0.3: That CBS Television reality series was a televised audition contest to become lead singer of the hard rock supergroup 'Rock Star Supernova'.
Sentence 1: Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and founding members of the rock band Chicago.
  Fact 1.0: Terry Alan Kath was born on January 31, 1946.
  Fact 1.1: Terry Alan Kath died on January 23, 1978.
  Fact 1.2: Terry Alan Kath was an American musician.
  Fact 1.3: Terry Alan Kath was an American songwriter.
  Fact 1.4: Terry Alan Kath was best known as the original guitarist of the rock band Chicago.
  Fact 1.5: Terry Alan Kath was one of the lead singers of the rock band Chicago.
  Fact 1.6: Terry Alan Kath was a founding member of the rock band Chicago.

Retrieved items:
<item 1>
Luther Campbell
Luther Roderick Campbell (born December 22, 1960), also known as Luke Skyywalker and simply Luke, is an American record label owner, rap performer, promoter,
and actor.

 He is best known as a one-time member and leader of rap group 2 Live Crew, and star of his own short-lived show on VH1, "Luke's Parental Advisory".

 As a result of one of the group's songs, which used a parody of Roy Orbison's "Oh, Pretty Woman", Campbell was party to "Campbell v. Acuff-Rose Music, Inc.",
which was argued in front of the U.S. Supreme Court.
</item 1>

<item 2>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 2>

<item 3>
Greg Davis (musician)
Greg Davis is an American electronic musician who has recorded albums drawing from a wide variety of sources, including guitar, field recording, various
world/ethnic/traditional instruments, percussion, and voice, all processed through digital manipulation.

 After years of experience in hip-hop groups, jazz combos, free improvisation, and experimental composition, Davis moved toward computer-based music in 1997.

 At Depaul University in Chicago, he studied classical and jazz guitar alongside composition and jazz studies.

 In 1997, he started his own label, Autumn Records, to release his own music and the music of others.

 Davis moved to Boston in 1999 to pursue a master's degree in composition (which he received in June 2001) while independently immersing himself in the study of
electronic music.

 Since 2001, he has played shows all around the world and released records on a number of different labels.

 He has collaborated with Keith Fullerton Whitman, Ben Vida, Sebastien Roux, Chris Weisman, Steven Hess, Jeph Jerman, Akron/Family, Toby Aronson (as
Harmonizer), and Zach Wallace (as Sun Circle).
</item 3>

<item 4>
Roger Kitter
Roger Kitter (20 October 1949 – 3 January 2015) was an English actor best known for playing Captain Alberto Bertorelli in series 7 of the British sitcom TV
series "'Allo 'Allo!

".

 He had previously appeared weekly with Lulu throughout the 10-week run of her 1973 BBC1 series "It's Lulu".

 With Kaplan Kaye he also recorded a song "Chalk Dust – the Umpire Strikes Back" using the moniker 'The Brat'.

 Released on the Hansa label, it entered the UK Singles Chart on 10 July 1982; it reached a peak of number 19, and remained in the chart for 8 weeks.

 The song was a Top 10 hit in the Netherlands, Belgium and South Africa, and lampooned John McEnroe complaining about line calls in tennis ("The ball's in,
everyone can see that the ball's in!")

.

 He was also an impressionist, who provided the voice of Tommy Cooper in the Lego 'Kipper' advertisement.
</item 4>

<item 5>
Leonard Schrader
Leonard Schrader (November 30, 1943 – November 2, 2006) was an American screenwriter and director, most notable for his ability to write Japanese language films
and for his many collaborations with his brother, Paul Schrader.

 He earned an Academy Award Nomination for the screenplay he wrote for the film "Kiss of the Spider Woman".
</item 5>

<item 6>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 6>

<item 7>
Toshi (musician)
Toshimitsu Deyama (出山利三 , Deyama Toshimitsu , born October 10, 1965 in Tateyama, Chiba) , known exclusively by his stage name Toshi, is a Japanese singer and
songwriter.

 He is best known as the lead vocalist and a co-founder of the heavy metal band X Japan, which disbanded in 1997.

 Toshi then went on to have an extensive solo career.

 In 2007, X Japan reunited and began an ongoing world tour in 2010.

 His distinctive, impassioned tenor vocals have been compared to those of Steve Perry.
</item 7>

<item 8>
Gene Mako
His father, Bartholomew Mako (Hungarian: "Makó Bertalan" ), graduated from the Budapest Academy of Fine Arts in 1914.

 He started to work as a draftsman for his mentor Viktor Madarász.

 He was an avid soccer player himself.

 He fought in World War I.

 After the war, he left Hungary with his wife, Georgina Elizabeth Farkas Mako (Hungarian: "Makó Farkas Erzsébet Georgina" ) and only son, traveling first to
Italy, then stopping for three years in Buenos Aires, Argentina, before settling in Los Angeles, California.

 There he created works for public places like churches, libraries and post offices.

 Gene attended to the Glendale High School and the University of Southern California although he was offered a Hungarian University Scholarship in the meantime.

 He quit before graduation.
</item 8>

<item 9>
OK Go
OK Go is an American rock band originally from Chicago, Illinois, now based in Los Angeles, California.

 The band is composed of Damian Kulash (lead vocals, guitar), Tim Nordwind (bass guitar and vocals), Dan Konopka (drums and percussion) and Andy Ross (guitar,
keyboards and vocals), who joined them in 2005, replacing Andy Duncan.

 The band is known for its often quirky and elaborate one-take music videos.
</item 9>

<item 10>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 10>

<item 11>
Lukas Rossi
Lukas Rossi (born December 21, 1976) is a Canadian rock musician and was the winner of the CBS Television reality series "" - a televised audition contest to
become lead singer of the hard rock supergroup "Rock Star Supernova".
</item 11>

<item 12>
Matt Thiessen
Matthew Arnold "Matt" Thiessen (born August 12, 1980) is a Canadian-American musician, singer and songwriter known for being co-founder, lead singer, guitarist,
pianist, and primary songwriter for the Christian rock band Relient K.

 With Relient K, he has released eight full-length albums, including three that were certified Gold, and three that peaked in the top twenty on the "Billboard"
200.

 Outside of his work with Relient K, Thiessen maintains a low-profile side project called Matthew Thiessen and the Earthquakes.

 In 2009, he co-produced and collaborated on Owl City's album "Ocean Eyes".
</item 12>

<item 13>
Terry Glaze
Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American
heavy metal bands Lord Tracy and Pantera.
</item 13>

<item 14>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 14>

<item 15>
Mike Mattison
Mike Mattison is an American musician and vocalist of the Grammy Award-winning blues rock/soul group, the Tedeschi Trucks Band, as well as lead vocalist and
co-founder of the blues rock trio Scrapomatic.

 Mattison's vocal sound has been described as "strong," with an "expressive blues voice".

 As lead vocalist of Scrapomatic, he picked up a nomination for Minnesota Music Awards best male vocalist, and both he and co-founder Paul Olsen were also
nominated for best R&B Group.

 Mattison was previously the lead vocalist of the Grammy Award winning Derek Trucks Band and has been a main songwriter of all three bands.

 He is also an active essayist who publishes on music and poetry.

 Since 2013 Mattison and Ernest Suarez have edited “Hot Rocks: Songs and Verse,” an ongoing feature in Five Points: A Journal of Literature and Art.
</item 15>

<item 16>
Graph query row:
person: Lukas Rossi
nationality: Canadian
</item 16>

<item 17>
Sandy Rothman
Sandy Rothman (born January 30, 1946, Miami, Florida) is a San Francisco Bay Area bluegrass multi-instrumentalist and record producer.

 He plays mandolin, dobro and banjo, and he also sings.

 Rothman was a friend and colleague of Grateful Dead bandleader Jerry Garcia, and a member of the Jerry Garcia Acoustic Band.

 He played bluegrass with Garcia and David Nelson as the Black Mountain Boys in 1964, and has played with Bill Monroe and his Blue Grass Boys, Earl Taylor, Red
Allen, Jimmie Skinner, Larry Sparks, the Kentucky Colonels, Country Joe McDonald, Kathy Kallick and Clarence White, among other musicians.

 He has been described as "one of the chief biscuits when and where bluegrass music is discussed, scribed, or performed in northern California."
</item 17>

<item 18>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 18>

<item 19>
Graph query row:
person: Terry Alan Kath
nationality: American
</item 19>

<item 20>
Steve Augeri
Steve Augeri (born January 30, 1959) is an American rock singer best known for his work with Tall Stories, Tyketto, and Journey.
</item 20>
=== END ITEM id=10ba0afef6824434 ===

=== ITEM id=fbf02fa19e3647f6 ===
Gold sentences and facts:
Sentence 0: His roles continued in the 1990s with the TV series Cracker ( 1993 -- 1996 , returning in 2006 for a one - off special ) , in which he starred as forensic psychologist Dr. Edward `` Fitz '' Fitzgerald . The role won him three BAFTA awards . Roles in bigger films followed ; the James Bond films GoldenEye ( 1995 ) and The World Is Not Enough ( 1999 ) , a supporting role in From Hell ( 2001 ) , as well as half - giant Rubeus Hagrid in the Harry Potter films ( 2001 -- 2011 ) . J.K. Rowling , author of the Harry Potter series , had Coltrane at the top of her list to play Hagrid and , when asked whom she would like to see in the role , responded `` Robbie Coltrane for Hagrid '' in one quick breath . There is also an unnamed 8ft actor who stands in for the 6ft 1in Coltrane in some scenes .
  Fact 0.0: His roles continued in the 1990s.
  Fact 0.1: He appeared in the TV series Cracker from 1993 to 1996.
  Fact 0.2: He returned to the TV series Cracker in 2006 for a one-off special.
  Fact 0.3: In Cracker he starred as forensic psychologist Dr. Edward "Fitz" Fitzgerald.
  Fact 0.4: The role in Cracker won him three BAFTA awards.
  Fact 0.5: Roles in bigger films followed.
  Fact 0.6: He appeared in the James Bond film GoldenEye (1995).
  Fact 0.7: He appeared in the James Bond film The World Is Not Enough (1999).
  Fact 0.8: He had a supporting role in From Hell (2001).
  Fact 0.9: He played half-giant Rubeus Hagrid in the Harry Potter films from 2001 to 2011.
  Fact 0.10: J.K. Rowling, author of the Harry Potter series, had him at the top of her list to play Hagrid.
  Fact 0.11: When asked whom she would like to see in the role, Rowling responded "Robbie Coltrane for Hagrid" in one quick breath.
  Fact 0.12: An unnamed 8ft actor stands in for the 6ft 1in Coltrane in some scenes.
Sentence 1: Robbie Coltrane OBE Coltrane in April 2007 Anthony Robert McMillan ( 1950 - 03 - 30 ) 30 March 1950 ( age 67 ) Rutherglen , South Lanarkshire , Scotland Nationality British Alma mater University of Edinburgh Occupation Actor , Author Years active 1979 -- present Height 6 ft 1 in ( 185 cm ) Spouse ( s ) Rhona Gemmell ( m . 1999 -- 2003 ) Children
  Fact 1.0: Robbie Coltrane holds the OBE honour.
  Fact 1.1: A photo caption shows Coltrane in April 2007.
  Fact 1.2: Coltrane's birth name is Anthony Robert McMillan.
  Fact 1.3: Coltrane was born on 30 March 1950.
  Fact 1.4: Coltrane is listed as age 67.
  Fact 1.5: Coltrane was born in Rutherglen, South Lanarkshire, Scotland.
  Fact 1.6: Coltrane's nationality is British.
  Fact 1.7: Coltrane's alma mater is the University of Edinburgh.
  Fact 1.8: Coltrane's occupations are actor and author.
  Fact 1.9: Coltrane has been active as a performer from 1979 to the present.
  Fact 1.10: Coltrane's height is 6 ft 1 in (185 cm).
  Fact 1.11: Coltrane's spouse was Rhona Gemmell, married from 1999 to 2003.
  Fact 1.12: The children field is listed with no value.

Retrieved items:
<item 1>
Robbie Coltrane
Robbie Coltrane - wikipedia Robbie Coltrane Jump to : navigation , search Robbie Coltrane OBE Coltrane in April 2007 Anthony Robert McMillan ( 1950 - 03 - 30 )
30 March 1950 ( age 67 ) Rutherglen , South Lanarkshire , Scotland Nationality British Alma mater University of Edinburgh Occupation Actor , Author Years active
1979 -- present Height 6 ft 1 in ( 185 cm ) Spouse ( s ) Rhona Gemmell ( m . 1999 -- 2003 ) Children Robbie Coltrane , OBE ( born Anthony Robert McMillan ; 30
March 1950 ) is a Scottish actor and author . He is known for his roles as Rubeus Hagrid in the Harry Potter films , as Valentin Dmitrovich Zukovsky in the
James Bond films GoldenEye and The World Is Not Enough , and as Dr. Eddie `` Fitz '' Fitzgerald in the British TV series Cracker during the 1990s .
</item 1>

<item 2>
Harry Potter (film series)
Archived from the original on 26 February 2009 . Retrieved 3 March 2009 . Jump up ^ `` DH Part 1 and 2 in 3D and 2D '' . Snitchseeker.com. 19 November 2010 .
Retrieved 2 March 2011 . Jump up ^ `` Part 1 Not in 3D '' . Cinemablend.com. 8 October 2010 . Retrieved 2 March 2011 . Jump up ^ Gottfried , Miriam ( August 8 ,
2016 ) . `` Why Harry Potter Is NBCUniversal 's Chosen One '' . The Wall Street Journal . Retrieved August 8 , 2016 . Jump up ^ Flint , Joe ( August 8 , 2016 )
. `` NBCUniversal Places Big Bet on ' Harry Potter , ' ' Fantastic Beasts ' '' . The Wall Street Journal . Retrieved August 8 , 2016 . Jump up ^ `` Harry Potter
Films Get Darker and Darker '' . Wall Street Journal . 18 November 2010 .
</item 2>

<item 3>
Harry Potter (film series)
Retrieved 8 July 2007 . Jump up ^ Davidson , Paul ( 15 March 2000 ) . `` Harry Potter Director Narrowed Down '' . IGN . Archived from the original on 6 December
2008 . Retrieved 8 July 2007 . Jump up ^ `` Terry Gilliam bitter about Potter '' . Wizard News . 29 August 2005 . Retrieved 8 July 2007 . ^ Jump up to : Linder
, Bran ( 28 March 2000 ) . `` Chris Columbus to Direct Harry Potter '' . IGN . Archived from the original on 13 January 2008 . Retrieved 8 July 2007 . Jump up ^
Sragow , Michael ( 24 February 2000 ) . `` A Wizard of Hollywood '' . Salon . Retrieved 8 July 2007 . Jump up ^ Linder , Brian ( 30 March 2000 ) . `` Chris
Columbus Talks Potter '' . IGN . Archived from the original on 6 December 2008 . Retrieved 8 July 2007 .
</item 3>

<item 4>
Robbie Coltrane
Jump up ^ `` Robbie Coltrane 's magical career '' . BBC News . 31 December 2005 . Jump up ^ `` Robbie Coltrane biography '' . Tiscali.co.uk . Retrieved 15
August 2011 . Jump up ^ Paton , Maureen ( 20 March 2003 ) . `` ' Hagrid ? I 'm just Dad ' '' . London : Telegraph . Jump up ^ `` Scotland on Sunday '' .
Scotlandonsunday.scotsman.com . Retrieved 15 August 2011 . Jump up ^ `` Dr Edward `` Fitz '' Fitzgerald `` . Crackertv.co.uk . Retrieved 15 August 2011 . Jump
up ^ `` j.k. rowling '' . Neatorama . Retrieved 15 August 2011 . Jump up ^ Alderson , Andrew ( 11 November 2001 ) . `` ' They really do look as I 'd imagined
they would inside my head ' '' . The Sunday Telegraph . Accio-quote.org . Retrieved 15 August 2011 . ( Accio Quote !
</item 4>

<item 5>
Harry Potter (film series)
Retrieved 8 July 2007 . Jump up ^ Brian Linder ( 17 May 2000 ) . `` Bewitched Warner Bros. Delays Potter '' . IGN . Retrieved 8 July 2007 . Jump up ^ ``
Ultimate Edition : Screen Test , Trio Casting and Finding Harry Potter '' . Mugglenet.com . Archived from the original on 23 June 2011 . Retrieved 19 October
2017 . ^ Jump up to : `` Young Daniel gets Potter part '' . BBC Online . 21 August 2000 . Jump up ^ `` Daniel Radcliffe , Rupert Grint and Emma Watson bring
Harry , Ron and Hermione to life for Warner Bros. Pictures ' `` Harry Potter and the Sorcerer 's Stone '' `` . Warner Brothers . 21 August 2000 . Archived from
the original on 14 April 2002 . Retrieved 26 August 2010 . Jump up ^ `` Warner Bros. Studio Tour London - The Making of Harry Potter '' . www.wbstudiotour.co.uk
. Jump up ^ `` Warner Bros.
</item 5>

<item 6>
Harry Potter (film series)
www.wbstudiotour.co.uk . Jump up ^ `` Warner Bros. Pictures mentions J.K. Rowling as producer '' . Business Wire. 20 September 2010 . Retrieved 2 March 2011 .
Jump up ^ Richards , Olly ( 14 March 2008 ) . `` Potter Producer Talks Deathly Hallows '' . Empire . Retrieved 14 March 2008 . ^ Jump up to : Gilbey , Ryan ( 7
July 2011 ) . `` Ten years of making Harry Potter films , by cast and crew '' . The Guardian . London . Retrieved 12 September 2012 . ^ Jump up to : ``
Christopher Columbus Remembers Harry Potter '' . Empire Online . Retrieved 9 September 2012 . We realised that these movies would get progressively darker .
Again , we did n't know how dark but we realised that as the kids get older , the movies get a little edgier and darker . Jump up ^ `` Harry Potter , Dissected
'' . The New York Times . 14 July 2007 .
</item 6>

<item 7>
Harry Potter (film series)
Warner Bros. had initially planned to release the first film over the 4 July 2001 weekend , making for such a short production window that several of the
originally proposed directors had withdrawn themselves from contention . Eventually , due to time constraints , the date was put back to 16 November 2001 .
Casting the roles of Harry , Ron , and Hermione Daniel Radcliffe , Emma Watson , and Rupert Grint at the world premiere of Harry Potter and the Deathly Hallows
-- Part 2 in Trafalgar Square , London on 7 July 2011 . In 2000 , after a seven - month search , lead actor Daniel Radcliffe was discovered by producer David
Heyman and writer Steve Kloves seated just behind them in a theatre . In Heyman 's own words , `` There sitting behind me was this boy with these big blue eyes
. It was Dan Radcliffe . I remember my first impressions : He was curious and funny and so energetic . There was real generosity too , and sweetness . But at
the same time he was really voracious and with hunger for knowledge of whatever kind . ''
</item 7>

<item 8>
Robbie Coltrane
Contents ( hide ) 1 Early life and education 2 Career 3 Personal life 4 Filmography and awards 4.1 Film 4.2 Television 4.3 Other awards 5 References 6 External
links Early life and Education ( edit ) Coltrane was born Anthony Robert McMillan in Rutherglen , South Lanarkshire , Scotland , the son of Jean Ross ( née
Howie ) , a teacher and pianist , and Ian Baxter McMillan , a general practitioner who also served as a forensic police surgeon . He has an older sister , Annie
, and a younger sister , Jane . Coltrane is the great - grandson of Scottish businessman Thomas W. Howie and the nephew of businessman Forbes Howie . He was
educated at Glenalmond College , an independent school in Perthshire , from which he was nearly expelled after hanging the prefects ' gowns from the school
clocktower . Though he later described his experiences there as deeply unhappy , he played for the rugby First XV , was head of the school 's debating society
and won prizes for his art .
</item 8>

<item 9>
Harry Potter (film series)
Notable recurring cast members include Helena Bonham Carter as Bellatrix Lestrange , Warwick Davis as Filius Flitwick , Ralph Fiennes as Lord Voldemort ,
Brendan Gleeson as Alastor Moody , Richard Griffiths as Vernon Dursley , Jason Isaacs as Lucius Malfoy , Gary Oldman as Sirius Black , Fiona Shaw as Petunia
Dursley , Timothy Spall as Peter Pettigrew , David Thewlis as Remus Lupin , Emma Thompson as Sybill Trelawney , Mark Williams as Arthur Weasley , and Julie
Walters as Molly Weasley . The series has seen many returning crew members from various departments , including Tim Burke , visual effects supervisor ; Peter
Doyle , digital film colourist ; Nick Dudman , make - up and creature effects designer ; David Holmes , stunt double ; Amanda Knight , make - up artist ;
Stephenie McMillan , set designer ; Greg Powell , stunt coordinator ; Jany Temime , costume designer ; and Fiona Weir , casting director . Set design The Hall
of Christ Church in Oxford , England , the inspiration for the studio film set of The Great Hall of Hogwarts . The production designer for all eight films is
Stuart Craig .
</item 9>

<item 10>
Robbie Coltrane
Eddie ' Fitz ' Fitzgerald Three British Academy Television Awards for Best Actor ( 1994 , 1995 and 1996 ) Broadcasting Press Guild Award for Best Actor Royal
Television Society Award for Best Actor -- Male Nominated -- CableACE Award for Best Actor in a Movie or Miniseries For episode `` Brotherly Love '' ( parts I ,
II and III ) . 1997 Coltrane 's Planes and Automobiles 6 - part Documentary 1998 Ebb - Tide , The The Ebb - Tide Capt . Chisholm 1999 Alice in Wonderland Ned
Tweedledum 2003 Comic Relief : The Big Hair Do Hagrid 2003 The Planman Jack Lennox QC Pride James Frasier Michael Moon `` Goodnight , Seattle '' 2005 Still Game
Davie Season 4 Episode 3 : `` Dial - A-Bus '' 2006 Cracker : Nine Eleven Dr. Eddie ' Fitz ' Fitzgerald 2007 Robbie Coltrane -- B Road Britain TV Documentary
2009 Murderland D.I.
</item 10>

<item 11>
Harry Potter (film series)
19 November 2010 . Retrieved 30 September 2012 . Jump up ^ `` A Wizard Comes Of Age '' . Retrieved 29 September 2012 . ^ Jump up to : `` Kodak Celebrates the
Oscars ® Feature : Harry Potter and the Deathly Hallows -- Part 1 '' . Kodak . Archived from the original on 25 May 2013 . Retrieved 29 September 2012 . Jump up
^ `` Deathly Hallows to Be Shot Using `` Loads of Hand - Held Cameras , '' Tom Felton Talks Sectumsempra in Half - Blood Prince `` . The Leaky Cauldron. 31
March 2009 . Retrieved 31 March 2009 . Jump up ^ `` Lensers are n't afraid of the dark '' . Variety . 12 December 2012 . Retrieved 30 September 2012 . What I
loved about the last film is that David pushed me to go dark , which all cinematographers love to do . And usually you 're fighting with the producers ( about
the look ) but they all wanted it dark and atmospheric , too .
</item 11>

<item 12>
Robbie Coltrane
Hyde voice Van Helsing Mr. Hyde voice 2005 Harry Potter and the Goblet of Fire Rubeus Hagrid 2006 Stormbreaker The Prime Minister of Europe 2006 Provoked Lord
Edward Foster 2007 Harry Potter and the Order of the Phoenix Rubeus Hagrid 2008 Tale of Despereaux , The The Tale of Despereaux Gregory voice 2008 Brothers
Bloom , The The Brothers Bloom The Curator 2009 Harry Potter and the Half - Blood Prince Rubeus Hagrid 2009 Gooby Gooby voice Harry Potter and the Deathly
Hallows -- Part 1 Rubeus Hagrid 2011 Harry Potter and the Deathly Hallows -- Part 2 Rubeus Hagrid 2012 Brave Lord Dingwall voice Great Expectations Mr.
</item 12>

<item 13>
Harry Potter (film series)
2001 ) The Chamber of Secrets ( 2002 ) The Prisoner of Azkaban ( 2004 ) The Goblet of Fire ( 2005 ) The Order of the Phoenix ( 2007 ) The Half - Blood Prince (
2009 ) The Deathly Hallows -- Part 1 ( 2010 ) The Deathly Hallows -- Part 2 ( 2011 ) Music The Philosopher 's Stone The Chamber of Secrets The Prisoner of
Azkaban The Goblet of Fire The Order of the Phoenix The Half - Blood Prince The Deathly Hallows -- Part 1 The Deathly Hallows -- Part 2 Related Cast members
Production of The Deathly Hallows Characters Main Harry Potter Ron Weasley Hermione Granger Lord Voldemort Albus Dumbledore Severus Snape Rubeus Hagrid Draco
Malfoy Supporting Ginny Weasley Fred and George Weasley Hogwarts staff Order of the Phoenix Dumbledore 's Army Death Eaters Fictional universe Hogwarts Magic
Magical creatures Magical objects Ministry of Magic Muggle Places Potions Quidditch Related works Fantastic Beasts and Where to Find Them Quidditch Through the
Ages The Tales of Beedle the Bard Prequel Pottermore The Cursed Child Hogwarts
</item 13>

<item 14>
Robbie Coltrane
J.K. Rowling , author of the Harry Potter series , had Coltrane at the top of her list to play Hagrid and , when asked whom she would like to see in the role ,
responded `` Robbie Coltrane for Hagrid '' in one quick breath . There is also an unnamed 8ft actor who stands in for the 6ft 1in Coltrane in some scenes .
Coltrane has also presented a number of documentary programmes for the British ITV network based around his twin passions for travel and transportation .
Coltrane in a Cadillac ( 1993 ) saw him cross North America from Los Angeles to New York behind the wheel of a 1951 Cadillac Series 62 coupe convertible , a
journey of 3,765 miles ( 6,059 km ) which he completed in 32 days . In 1997 , Coltrane appeared in a series of six programmes under the title Coltrane 's Planes
and Automobiles , in which he extolled the virtues of the steam engine , the diesel engine , the supercharger , the V8 engine , the two - stroke engine , and
the jet engine .
</item 14>

<item 15>
Robbie Coltrane
1992 ) , and daughter Alice ( b . 1998 ) . Filmography and Awards ( edit ) Film ( edit ) Year Title Role Notes 1980 Flash Gordon Man at air field 1980 Death
Watch Limousine Driver 1982 Britannia Hospital Striking worker on picket line Non-speaking role Ghost Dance George Krull Rhun 1984 Chinese Boxes Harwood 1985
National Lampoon 's European Vacation Man in bathroom 1985 Supergrass , The The Supergrass Det . Sgt .
</item 15>

<item 16>
Harry Potter (film series)
My favourite character is Hermione . ' And I think for some weird reason , from that moment on , she sort of trusted me . '' Cast and crew See also : List of
Harry Potter cast members Aside from the three lead actors , other notable cast members include Robbie Coltrane as Rubeus Hagrid , Tom Felton as Draco Malfoy ,
Alan Rickman as Severus Snape , and Dame Maggie Smith as Minerva McGonagall . Richard Harris , who played the role of Professor Albus Dumbledore , died on 25
October 2002 causing the role to be re-cast for the third instalment , Harry Potter and the Prisoner of Azkaban . David Heyman and director Alfonso Cuarón chose
Michael Gambon to portray the character of Dumbledore , which he did for all succeeding films .
</item 16>

<item 17>
Harry Potter (film series)
Radcliffe had already established himself as an actor in the 1999 BBC television production of David Copperfield in which he played the title role 's childhood
years . Heyman persuaded Radcliffe 's parents to allow him to audition for the part of Harry Potter , which involved Radcliffe being filmed . ( This screen test
footage was released via the first set of Ultimate Editions in 2009 . ) Rowling was enthusiastic after viewing Radcliffe 's filmed test , saying she did n't
think there was a better choice for the part of Harry Potter . Also in 2000 , the then unknown British actors Emma Watson and Rupert Grint were selected from
thousands of auditioning children to play the roles of Hermione Granger and Ron Weasley , respectively . Their only previous acting experience was in school
plays . Grint was eleven years old and Watson ten at the time they were cast . Los Angeles Times writer Geoff Boucher , who conducted the above - mentioned
interview with Heyman , added that the casting of the three major roles `` is especially impressive in hindsight .
</item 17>

<item 18>
Robbie Coltrane
Douglas Hain 2009 The Gruffalo The Gruffalo TV film ( children 's ) , voice 2011 Lead Balloon Donald Series 4 Episode 4 : `` Off '' Series 4 Episode 5 : ``
Blade '' Series 4 Episode 6 : `` End '' 50 Greatest Harry Potter Moments Himself Narrator The Gruffalo 's Child The Gruffalo TV film ( children 's ) , voice
2016 National Treasure Paul Finchley TV film Nominated -- British Academy Television Award for Best Actor Other Awards ( edit ) Won Evening Standard British
Film Award -- Peter Sellers Award for Comedy 1990 . He was awarded the OBE ( Officer of the Order of the British Empire ) in the 2006 New Year Honours for his
services to drama . In 2011 was honoured for his `` outstanding contribution '' to film as the British Academy Scotland Awards ( `` BAFTA Scotland Awards '' ) .
References ( edit ) Jump up ^ `` Robbie Coltrane Biography ( 1950 -- ) '' . Filmreference.com . Retrieved 15 August 2011 . Jump up ^ `` Robbie Coltrane 's
magical career '' . BBC News .
</item 18>

<item 19>
Robbie Coltrane
External links ( edit ) Wikimedia Commons has media related to Robbie Coltrane . Robbie Coltrane on IMDb Robbie Coltrane biography and credits at the British
Film Institute 's Screenonline The Comic Strip Ade Edmondson Rik Mayall Nigel Planer Peter Richardson Dawn French Jennifer Saunders Alexei Sayle Keith Allen
Robbie Coltrane Pete Richens Select episodes and films Five Go Mad in Dorset The Bullshitters : Roll Out The Gunbarrel The Supergrass Eat the Rich The Strike
Mr. Jolly Lives Next Door The Yob Did n't You Kill My Brother ? South Atlantic Raiders GLC : The Carnage Continues ...
</item 19>

<item 20>
Robbie Coltrane
Retrieved 15 August 2011 . ( Accio Quote ! , the Largest Archive of J.K. Rowling quotes on the web ) Jump up ^ Ezard , John ( 5 June 2002 ) . `` Size means
everything as Harry 's big secret slips out '' . The Guardian . Retrieved 1 October 2016 . Jump up ^ Femia , Will ( 13 November 2001 ) . `` Chat Flashback : The
cinematic debut of Rubeus Hagrid '' . MSNBC . NBC News . Retrieved 1 October 2016 . In real life , I 'm 6'1 '' -- each way pretty well , north and south and
east and west , unfortunately Jump up ^ The Robbie Coltrane Special at the Internet Movie Database Jump up ^ `` The Gruffalo 's Child '' . BBC One . Retrieved
10 December 2011 . External links ( edit ) Wikimedia Commons has media related to Robbie Coltrane .
</item 20>
=== END ITEM id=fbf02fa19e3647f6 ===

=== ITEM id=d46586ef9009e1a1 ===
Gold sentences and facts:
Sentence 0: The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.
  Fact 0.0: The Straight Story is a 1999 film.
  Fact 0.1: The Straight Story is internationally co-produced.
  Fact 0.2: The Straight Story is a biographical road drama film.
  Fact 0.3: The Straight Story was directed by David Lynch.
Sentence 1: Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.
  Fact 1.0: Frozen is a 2013 film.
  Fact 1.1: Frozen is American.
  Fact 1.2: Frozen is a 3D computer-animated film.
  Fact 1.3: Frozen is a musical fantasy film.
  Fact 1.4: Frozen was produced by Walt Disney Animation Studios.
  Fact 1.5: Frozen was released by Walt Disney Pictures.

Retrieved items:
<item 1>
The Straight Story
The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.

 The film was edited and produced by Mary Sweeney, Lynch's longtime partner and co-worker.

 She co-wrote the script with John E. Roach.

 The film is based on the true story of Alvin Straight's 1994 journey across Iowa and Wisconsin on a lawn mower.

 Alvin (Richard Farnsworth) is an elderly World War II veteran who lives with his daughter Rose (Sissy Spacek), a kind woman with an intellectual disability.

 When he hears that his estranged brother Lyle (Harry Dean Stanton) has suffered a stroke, Alvin makes up his mind to go visit him and hopefully make amends
before he dies.

 Because Alvin's legs and eyes are too impaired for him to receive a driving license, he hitches a trailer to his recently purchased thirty-year-old John Deere
110 Lawn Tractor, having a maximum speed of about 5 miles per hour, and sets off on the 240 mile journey from Laurens, Iowa to Mount Zion, Wisconsin.
</item 1>

<item 2>
The Blizzard (1923 film)
The Blizzard is a 1923 Swedish drama film directed by Mauritz Stiller, starring Einar Hanson, Mary Johnson, Pauline Brunius and Hugo Björne.

 The film's original Swedish title is Gunnar Hedes saga, which means "The story of Gunnar Hede".

 The narrative revolves a student who tries to save his family's mansion which is facing bankruptcy.

 The film is loosely based on the Selma Lagerlöf novel "The Tale of a Manor".
</item 2>

<item 3>
Robert Lopez
Robert Lopez (born February 23, 1975) is an American songwriter of musicals, best known for co-creating "The Book of Mormon" and "Avenue Q", and for composing
the songs featured in the Disney animated film "Frozen".

 He is the youngest of only twelve people who have won an Emmy, a Grammy, an Oscar and a Tony Award, and the quickest (10 years) to win all four.
</item 3>

<item 4>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 4>

<item 5>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 5>

<item 6>
Fire and Ice (1983 film)
Fire and Ice is a 1983 American adult animated epic high fantasy adventure film directed by Ralph Bakshi.

 The film, a collaboration between Bakshi and Frank Frazetta, was distributed by 20th Century Fox, which also distributed Bakshi's 1977 release, "Wizards".

 The animated feature, based on characters Bakshi and Frazetta co-created, was made using the process of rotoscoping, in which scenes were shot in live action
and then traced onto animation cels.
</item 6>

<item 7>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 7>

<item 8>
Woman's film
The woman's film is a film genre which includes women-centered narratives, female protagonists and is designed to appeal to a female audience.

 Woman's films usually portray "women's concerns" such as problems revolving around domestic life, the family, motherhood, self-sacrifice, and romance.

 These films were produced from the silent era through the 1950s and early 1960s, but were most popular in the 1930s and 1940s, reaching their zenith during
World War II.

 Although Hollywood continued to make films characterized by some of the elements of the traditional woman's film in the second half of the 20th century, the
term itself disappeared in the 1960s.

 The work of directors George Cukor, Douglas Sirk, Max Ophüls, and Josef von Sternberg has been associated with the woman's film genre.

 Joan Crawford, Bette Davis, and Barbara Stanwyck were some of the genre's most prolific stars.
</item 8>

<item 9>
Søren Kierkegaard
Søren Aabye Kierkegaard ( or ; ] ; 5 May 1813 – 11 November 1855) was a Danish philosopher, theologian, poet, social critic and religious author who is widely
considered to be the first existentialist philosopher.

 He wrote critical texts on organized religion, Christendom, morality, ethics, psychology, and the philosophy of religion, displaying a fondness for metaphor,
irony and parables. Much of his philosophical work deals with the issues of how one lives as a "single individual", giving priority to concrete human reality
over abstract thinking and highlighting the importance of personal choice and commitment.

 He was against literary critics who defined idealist intellectuals and philosophers of his time, and thought that Swedenborg, Hegel, Goethe, Fichte, Schelling,
Schlegel and Hans Christian Andersen were all "understood" far too quickly by "scholars".
</item 9>

<item 10>
The Future of Oil: A Straight Story of the Canadian Oil Sands
The Future of Oil: A Straight Story of the Canadian Oil Sands
</item 10>

<item 11>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 11>

<item 12>
Frenemies (film)
Frenemies is a 2012 teen comedy-drama television film and anthology based on the novel of the same name by Alexa Young which premiered on Disney Channel.

 It features an ensemble cast starring Bella Thorne, Zendaya, Stefanie Scott, Nick Robinson, Mary Mouser and features Connor Price, Jascha Washington and Dylan
Everett.

 The film follows three pairs of teenage friends that go from friends to enemies and back again.

 The film was directed by Daisy Mayer and written by Dava Savel, Wendy Weiner, and Jim Krieg.

 The Disney Channel Original Movie premiered on January 13, 2012 in the United States and Canada.
</item 12>

<item 13>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007.

 The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions.

 The film is loosely based on characters from the children's book "A Day with Wilbur Robinson", by William Joyce.

 The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett.

 It was the first film released after John Lasseter became chief creative officer of Walt Disney Animation Studios.
</item 13>

<item 14>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 14>

<item 15>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 15>

<item 16>
Frozen (2013 film)
Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 53rd Disney animated feature film.

 Inspired by Hans Christian Andersen's fairy tale "The Snow Queen", the film tells the story of a fearless princess who sets off on a journey alongside a rugged
iceman, his loyal pet reindeer, and a naïve snowman to find her estranged sister, whose icy powers have inadvertently trapped the kingdom in eternal winter.
</item 16>

<item 17>
Winnie the Pooh (2011 film)
Winnie the Pooh is a 2011 American animated buddy musical comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 51st Disney animated feature film.

 Inspired by A. A. Milne's stories of the same name, the film is part of Disney's "Winnie the Pooh" franchise, the fifth theatrical "Winnie the Pooh" film
released, and Walt Disney Animation Studios' second adaptation of "Winnie-the-Pooh" stories.

 Jim Cummings reprises his vocal roles as Winnie the Pooh and Tigger, while series newcomers Travis Oates, Tom Kenny, Craig Ferguson, Bud Luckey, and Kristen
Anderson-Lopez provide the voices of Piglet, Rabbit, Owl, Eeyore, and Kanga, respectively.

 In the film, the aforementioned residents of the Hundred Acre Wood embark on a quest to save Christopher Robin from an imaginary culprit while Pooh deals with
a hunger for honey.
</item 17>

<item 18>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 18>

<item 19>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 19>

<item 20>
A Star Is Born (1976 film)
A Star Is Born is a 1976 American musical drama film telling the story of a young woman, played by Barbra Streisand, who enters show business, and meets and
falls in love with an established male star, played by Kris Kristofferson, only to find her career ascending while his goes into decline.

 It is a remake of two earlier versions – the 1937 version was a drama starring Janet Gaynor and Fredric March, and the 1954 version was a musical starring Judy
Garland and James Mason.

 It will be remade for a third time in 2018 starring Stefani Germanotta and Bradley Cooper.
</item 20>
=== END ITEM id=d46586ef9009e1a1 ===

=== ITEM id=8a04e79181a5131d ===
Gold sentences and facts:
Sentence 0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns in 1780 - 81 . In practice , the number of loyalists in military service was far lower than expected . Across the colonies , Patriots watched suspected Loyalists very closely , and would not tolerate any organized Loyalist opposition . Many outspoken or militarily active loyalists were forced to flee , especially to their stronghold of New York City . William Franklin , the royal governor of New Jersey and son of Patriot leader Benjamin Franklin , became the leader of the Loyalists after his release from a Patriot prison in 1778 . He worked to build Loyalist military units to fight in the war , but the number of volunteers was much fewer than London expected .
  Fact 0.0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War.
  Fact 0.1: Loyalists were called Tories, Royalists, or King's Men at the time.
  Fact 0.2: Loyalists were opposed by the Patriots.
  Fact 0.3: The Patriots were those who supported the revolution.
  Fact 0.4: The Patriots called the Loyalists "persons inimical to the liberties of America."
  Fact 0.5: Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the Crown.
  Fact 0.6: The British government acted in expectation of that, especially in the southern campaigns in 1780-81.
  Fact 0.7: In practice, the number of loyalists in military service was far lower than expected.
  Fact 0.8: Patriots watched suspected Loyalists very closely across the colonies.
  Fact 0.9: Patriots would not tolerate any organized Loyalist opposition.
  Fact 0.10: Many outspoken or militarily active loyalists were forced to flee.
  Fact 0.11: Loyalists fled especially to their stronghold of New York City.
  Fact 0.12: William Franklin was the royal governor of New Jersey.
  Fact 0.13: William Franklin was the son of Patriot leader Benjamin Franklin.
  Fact 0.14: William Franklin became the leader of the Loyalists after his release from a Patriot prison in 1778.
  Fact 0.15: William Franklin worked to build Loyalist military units to fight in the war.
  Fact 0.16: The number of volunteers for William Franklin's Loyalist military units was much fewer than London expected.

Retrieved items:
<item 1>
Loyalist (American Revolution)
1 A 9.2 B 9.3 C 9.4 D 9.5 E 9.6 F 9.7 G 9.8 H 9.9 I 9.10 J 9.11 K 9.12 L 9.13 M 9.14 N 9.15 O 9.16 P 9.17 R 9.18 S 9.19 T 9.20 V 9.21 W 9.22 X , Y , Z 10 See
also 11 References 12 Further reading 12.1 Compiled volumes of biographical sketches 12.2 Studies of individual Loyalists 12.3 Primary sources and guides to
manuscripts and the literature 13 External links 13.1 Videos Background ( edit ) The American Revolution was a civil war based on who would rule in the Thirteen
Colonies . Families were often divided as war forced colonists to choose sides in a conflict that remained for many years uncertain . Colonists , especially
recent arrivals , often felt themselves to be both American and British , subjects of the King , still owing a loyalty to the mother country .
</item 1>

<item 2>
Loyalist (American Revolution)
George Washington 's Mount Vernon . Jump up ^ `` The Loyalists '' . Jump up ^ Calhoun ( 1973 ) Jump up ^ Georgia Encyclopædia . Jump up ^ Robert M. Calhoon , in
' A companion to the American Revolution ' , ( 2000 ) ; p 235 . Jump up ^ John Adams has sometimes been cited as having claimed , in an 1813 letter , that one -
third of Americans supported the revolution and one - third were against . However , the passage in question actually refers to the French Revolution of 1789 .
Robert D. Marcus ( 1971 ) . The American Scene : Varieties of American History . p. 147 . See also `` Only 1 / 3 of Americans Supported the American Revolution
? '' , by William Marina . 6 - 28 - 2004 . Retrieved on July 14 , 2008 . Jump up ^ Ray Raphael ( 2012 ) . A People 's History of the American Revolution . The
New Press . p. 393 .
</item 2>

<item 3>
Loyalist (American Revolution)
Historian Robert Middlekauff summarized scholarly research on the nature of Loyalist support as follows : The largest number of loyalists were found in the
middle colonies : many tenant farmers of New York supported the king , for example , as did many of the Dutch in the colony and in New Jersey . The Germans in
Pennsylvania tried to stay out of the Revolution , just as many Quakers did , and when that failed , clung to the familiar connection rather than embrace the
new . Highland Scots in the Carolinas , a fair number of Anglican clergy and their parishioners in Connecticut and New York , a few Presbyterians in the
southern colonies , and a large number of the Iroquois Indians stayed loyal to the king . Johnson Hall , seat of Sir John Johnson in the Mohawk Valley New York
City and Long Island were the British military and political base of operations in North America from 1776 to 1783 and had a large concentration of Loyalists ,
many of whom were refugees from other states . According to Calhoon , Loyalists tended to be older and wealthier , but there were also many Loyalists of humble
means .
</item 3>

<item 4>
Loyalist (American Revolution)
`` Rip Van Winkle '' ( 1819 ) , short story by Washington Irving The Spy : a Tale of the Neutral Ground ( 1821 ) , novel by James Fenimore Cooper Oliver Wiswell
( 1940 ) , a novel by Kenneth Roberts The Book of Negroes ( 2007 ) by Lawrence Hill The Fort ( 2010 ) , novel by Bernard Cornwell Notable Loyalists ( edit )
Samuel Adams ( 1730 -- 1810 ) , Vermont physician ; not related to Samuel Adams the Patriot leader in Boston Rev. H. Addison of Maryland was forbidden to ever
live in his home state after the Revolution . Rev. John Agnew ( d . 1812 , New Brunswick ) served a Church of England parish in Suffolk , Virginia . Samuel
Aikens , Land grant dated 2 June 1785 Guysborough , Nova Scotia , Canada Andrew Allen ( 1740 -- 1825 ) , Pennsylvanian Delegate to the Second Continental
Congress Isaac Allen ( d .
</item 4>

<item 5>
Loyalist (American Revolution)
Many , like Maryland lawyer Daniel Dulaney , opposed taxation without representation , but would not break their oath to the King or take up arms against him .
In one of his many pamphlets , Dulaney wrote : `` There may be a time when redress may not be obtained . Till then , I shall recommend a legal , orderly , and
prudent resentment '' . Most hoped for a peaceful reconciliation , and were forced to choose sides by the Patriots who took control nearly everywhere in 1775 -
76 . Likely the earliest formal meeting , and use of the term `` royalist '' and the source of the United Empire Loyalist ( `` UEL '' ) acronym , took place in
Boston on October 28 , 1775 . At the meeting , held at the suggestion of General Thomas Gage , these Loyalists formed a society called `` The Loyalist
Associators despite the Unity of the Empire '' .
</item 5>

<item 6>
Loyalists were American colonists who remained loyal to the British Crown during the Revolutionary War. Also called Tories, Royalists, or King’s Men, they
opposed Patriots, who supported independence. Loyalist leaders promised Britain that thousands would fight for the Crown; British strategy, especially in the
southern campaigns of 1780–81, relied on this expected support.
</item 6>

<item 7>
Loyalist (American Revolution)
Approximately half the colonists of European ancestry tried to avoid involvement in the struggle -- some of them deliberate pacifists , others recent immigrants
, and many more simple apolitical folk . The patriots received active support from perhaps 40 to 45 percent of the white populace , and at most no more than a
bare majority . A jury finding from Kentucky County , Virginia in July 1780 , confiscating lands of two men adjudged to be British subject . Daniel Boone was
listed as a member of the jury . Before Calhoon 's work , estimates of the Loyalist share of the population were somewhat higher , at about one - third , but
these estimates are now rejected as too high by most scholars . In 1968 historian Paul H. Smith estimated there were about 400,000 Loyalists , or 16 % of the
white population of 2.25 million in 1780 .
</item 7>

<item 8>
Loyalist (American Revolution)
They felt themselves to be weak or threatened within American society and in need of an outside defender such as the British Crown and Parliament . They had
been promised freedom from slavery by the British . They felt that being a part of the British Empire was crucial in terms of commerce and their business
operations . Loyalism and military operations ( edit ) See also : Loyalists fighting in the American Revolution In the opening months of the Revolutionary War ,
the Patriots laid siege to Boston , where most of the British forces were stationed . Elsewhere there were few British troops and the Patriots seized control of
all levels of government , as well as supplies of arms and gunpowder . These actions were not without resistance . Especially in New York , New Jersey , and
parts of North and South Carolina , there was considerable ambivalence about the Patriot cause . Vocal Loyalists , often with the encouragement and assistance
of royal governors , recruited people to their side . In the South Carolina backcountry Loyalist recruitment oustripped that of Patriots .
</item 8>

<item 9>
The excerpt profiles American Revolution Loyalists from several colonies, including judges, lawyers, merchants, clergy, officials, and soldiers. Notable figures
include Benedict Arnold, who switched sides; Black Loyalist Boston King, who settled in Nova Scotia and helped found Freetown; New York historian Thomas Jones,
who fled to Britain; and officials such as Daniel Leonard, later Bermuda’s chief justice. Others served in Loyalist militias, supported the Crown, or resettled
in Canada.
</item 9>

<item 10>
Loyalist (American Revolution)
David Farnsworth ( d . 1778 ) , British agent hanged for his participation in a plot to undermine the American economy by distributing counterfeit currency
Elizabeth Graeme Fergusson , female Loyalist who wrote poems lamenting her husband 's desertion of her . These poems shared the grief that she and other women
left behind were feeling . William Franklin ( ca . 1730 -- 1813 ) , Governor of New Jersey , son of Benjamin Franklin Rebecca Franks ( 1760 -- 1823 ) ,
prominent member of Loyalist society in Philadelphia , Pennsylvania during the American Revolution Shaddrick Furman , a Virginia free black , was a guide and
information source for British troops . Upon his capture by Patriots , he was beaten and blinded . He received a pension of £ 18 per year for life from the
Loyalist Claims Commission .
</item 10>

<item 11>
The passage lists prominent American Revolution-era Loyalists and figures associated with Britain, including Simon Girty, an Indian liaison; Massachusetts
officials and merchants Harrison Gray, Joseph Gray, Ralph Inman, and Thomas Hutchinson; military officers John Hamilton and Reuben Hankinson; printer John Howe;
and Anglican bishop Charles Inglis. It also mentions runaway slave Joseph Harris, who smuggled supplies for the British, and the Harpe brothers, North Carolina
bandits allegedly considered America’s first serial killers.
</item 11>

<item 12>
Loyalist (American Revolution)
They were alienated when the Patriots resorted to violence , such as burning houses and tarring and feathering . They wanted to take a middle - of - the road
position and were angry when forced by the Patriots to declare their opposition . They had a long - standing sentimental attachment to Britain ( often with
business and family links ) . They were procrastinators who realized that independence was bound to come someday , but wanted to postpone the moment . They were
cautious and afraid that chaos and mob rule would result . Some were pessimists who lacked the confidence in the future displayed by the Patriots . Others
recalled the dreadful experiences of many Jacobite rebels after the failure of the last Jacobite rebellion as recently as 1745 who often lost their lands when
the Hanoverian government won . Other motives of the Loyalists included : They felt a need for order and believed that Parliament was the legitimate authority .
In New York , powerful families had assembled colony - wide coalitions of supporters , Men long associated with the De Lancey faction went along when its
leadership decided to support the crown .
</item 12>

<item 13>
Loyalist (American Revolution)
Most of the English - speaking settlers had arrived following the British conquest of Canada in 1759 -- 1760 , and were unlikely to support separation from
Britain . The older British colonies , Newfoundland and Nova Scotia ( including what is now New Brunswick ) also remained loyal and contributed military forces
in support of the Crown . In late 1775 the Continental Army sent a force into Quebec , led by General Richard Montgomery and Colonel Benedict Arnold , with the
goal of convincing the residents of Quebec to join the Revolution . Although only a minority of Canadians openly expressed loyalty to King George , about 1,500
militia fought for the King in the Siege of Fort St. Jean . In the region south of Montreal that was occupied by the Continentals , some inhabitants supported
the rebellion and raised two regiments to join the Patriot forces . In Nova Scotia , there were many Yankee settlers originally from New England , and they
generally supported the principles of the revolution . This element was declining in relative numbers and influence due to an influx of recent immigration from
the British isles , and they remained neutral during the war , and the influx was greatest in Halifax .
</item 13>

<item 14>
Loyalist (American Revolution)
Benjamin Franklin to Baron Francis Maseres , June 26 , 1785 ( Opinion of Benjamin Franklin on persons who called themselves `` Loyalists '' , whom he judged
better called `` Royalists '' ) Bibliography of the Loyalist Participation in the American Revolution compiled by the United States Army Center of Military
History `` Black Loyalists : Our History , Our People '' Haldimand Collection The main source for historians in the study of the settlement of the American
Loyalists in Canada . More than 20,000 letters and documents , now fully indexed , and free on the Web . James Chalmers and `` Plain Truth '' ( A Loyalist
Answers Thomas Paine ) The Loyalist Declaration of Independence published in The Royal Gazette , ( New York ) on November 17 , 1781 ( Transcription provided by
Bruce Wallace and posted on The On - Line Institute for Advanced Loyalist Studies . )
</item 14>

<item 15>
The passage surveys diverse American Revolution Loyalists—officials, clergy, merchants, soldiers, spies, writers, and Native leaders—including Benedict Arnold,
William Franklin, Joseph and Mary Brant, and Sir John Johnson. Black Loyalists sought freedom by aiding Britain; Dunmore’s Ethiopian Regiment fought under
“Liberty to Slaves,” while Boston King later helped found Freetown. Loyalists faced execution, imprisonment, or exile, often resettling in Canada, Britain, or
Sierra Leone
</item 15>

<item 16>
Loyalists included David Farnsworth, a British agent hanged in 1778 for distributing counterfeit currency; poet Elizabeth Graeme Fergusson, who mourned her
husband’s desertion and expressed the grief of women left behind; William Franklin, New Jersey’s governor and Benjamin Franklin’s son; and Rebecca Franks, a
prominent Philadelphia Loyalist. Shaddrick Furman, a free Black Virginian who guided and informed British troops, was captured, beaten, and blinded by Patriots
</item 16>

<item 17>
During the American Revolution, about half of European-descended colonists avoided involvement, while Patriots had active support from roughly 40–45%—at most a
bare majority. Historian Paul H. Smith estimated about 400,000 Loyalists, or 16% of the 2.25 million white population in 1780; earlier estimates of one-third
are now generally considered too high. In July 1780, a Kentucky County, Virginia jury—including Daniel Boone—ordered lands confiscated
</item 17>

<item 18>
Loyalist (American Revolution)
A United Empire Loyalist , Draper supported the British . Sir Robert Eden , 1st Baronet , of Maryland ( ca . 1741 -- 1784 ) , Provincial Governor of Maryland
and last Royal Governor of Maryland Samuel Ogden Edison grandfather of Thomas Edison Jacob Ellegood ( 1742 -- 1801 ) , Virginia - born farmer who became a
political figure in early New Brunswick Thomas Fairfax , 6th Lord Fairfax of Cameron ( 1693 -- 1781 ) , of Virginia was the only British peer resident in
Colonial America . David Fanning ( 1755 -- 1825 ) , commander of militia in North Carolina , and later Member of the Legislative Assembly of New Brunswick from
1791 to 1801 Edmund Fanning ( 1739 -- 1818 ) , commanded militia in the War of the Regulation and Loyalist militia in the American Revolution ; later Lieutenant
Governor of Nova Scotia and Saint John 's Island . David Farnsworth ( d .
</item 18>

<item 19>
Loyalist (American Revolution)
This took a heavy toll , putting many of them out of action for some time . There was a slave by the name of Boston King who joined the Loyalists and wound up
catching smallpox . Boston King and other soldiers who were sick were relocated to a different part of the camp so that they did not contaminate the healthy
soldiers . The survivors joined other British units and continued to serve throughout the war . Black colonials were often the first to come forward to
volunteer and a total of 12,000 African Americans served with the British from 1775 to 1783 . This factor had the effect of forcing the rebels to also offer
freedom to those who would serve in the Continental Army ; however , such promises were often reneged upon by both sides . Americans who gained their freedom by
fighting for the British became known as Black Loyalists . The British honored the pledge of freedom in New York City through the efforts of General Guy
Carleton who recorded the names of African Americans who had supported the British in a document called the Book of Negroes which granted freedom to slaves who
had escaped and assisted the British .
</item 19>

<item 20>
Loyalist (American Revolution)
Gilbert Stuart painted a portrait of James DeLancey around 1785 . It stays in the collection of the Metropolitan Museum of Art , a bequest of his descendant
George DeLancey Harris , Jr. of New York City & Annapolis Royal , NS . Loyalists in literature ( edit ) See also : Category : American Revolutionary War novels
The Adventures of Jonathan Corncob , Loyal American Refugee ( 1787 ) by Jonathan Corncob . According to Maya Jasanoff , `` traveling to London to file a claim
served as the opening gambit '' for this `` picaresque novel about the American Revolution '' .
</item 20>
=== END ITEM id=8a04e79181a5131d ===
