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

=== ITEM id=31a61d317359c141 ===
Gold sentences and facts:
Sentence 0: The film was directed by Robert Mulligan , and starred Gary Grimes as Hermie , Jerry Houser as his best friend Oscy , Oliver Conant as their nerdy young friend Benjie , Jennifer O'Neill as Hermie 's mysterious love interest , and Katherine Allentuck and Christopher Norris as a pair of girls whom Hermie and Oscy attempt to seduce . Mulligan also has an uncredited role as the voice of the adult Hermie . Maureen Stapleton ( Allentuck 's real - life mother ) also appears in a small , uncredited voice role ( calling after Hermie as he leaves the house in an early scene , and after he enters his room in a later scene ) .
  Fact 0.0: Robert Mulligan directed the film.
  Fact 0.1: Gary Grimes starred as Hermie.
  Fact 0.2: Jerry Houser starred as Hermie's best friend Oscy.
  Fact 0.3: Oliver Conant played Benjie, a nerdy young friend of Hermie and Oscy.
  Fact 0.4: Jennifer O'Neill played Hermie's mysterious love interest.
  Fact 0.5: Katherine Allentuck and Christopher Norris played a pair of girls whom Hermie and Oscy attempt to seduce.
  Fact 0.6: Robert Mulligan has an uncredited role as the voice of the adult Hermie.
  Fact 0.7: Maureen Stapleton is Katherine Allentuck's real-life mother.
  Fact 0.8: Maureen Stapleton has a small, uncredited voice role.
  Fact 0.9: Maureen Stapleton's voice calls after Hermie as he leaves the house in an early scene.
  Fact 0.10: Maureen Stapleton's voice calls after Hermie as he enters his room in a later scene.
Sentence 1: Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104 minutes Country United States Language English Budget $1 million Box office $32,063,634
  Fact 1.0: Summer of '42 has a theatrical release poster.
  Fact 1.1: Summer of '42 was directed by Robert Mulligan.
  Fact 1.2: Summer of '42 was produced by Richard A. Roth.
  Fact 1.3: Summer of '42 was written by Herman Raucher.
  Fact 1.4: Summer of '42 starred Jennifer O'Neill, Gary Grimes, Jerry Houser and Oliver Conant.
  Fact 1.5: Summer of '42 was narrated by Robert Mulligan.
  Fact 1.6: Summer of '42 had music by Michel Legrand.
  Fact 1.7: Summer of '42 had cinematography by Robert Surtees.
  Fact 1.8: Summer of '42 was edited by Folmar Blangsted.
  Fact 1.9: Summer of '42 was distributed by Warner Bros. Pictures.
  Fact 1.10: Summer of '42 was released on April 18, 1971.
  Fact 1.11: Summer of '42 has a running time of 104 minutes.
  Fact 1.12: Summer of '42 is a United States production.
  Fact 1.13: Summer of '42 is in English.
  Fact 1.14: Summer of '42 had a budget of $1 million.
  Fact 1.15: Summer of '42 had a box office of $32,063,634.

Retrieved items:
<item 1>
Summer of '42
The film is recognized by American Film Institute in these lists : 2002 : AFI 's 100 Years ... 100 Passions -- Nominated 2005 : AFI 's 100 Years of Film Scores
-- Nominated Sequel ( edit ) In 1973 , the film was followed by Class of ' 44 , a slice - of - life film made up of vignettes about Herman Raucher and Oscar
Seltzer 's experiences in college . Class of ' 44 involves the boys facing army service in the last year of World War II . The only crew member from Summer of '
42 to return to the project was Raucher himself , who wrote the script ; a new director and composer were brought in to replace Mulligan and Legrand . Of the
principal four cast members of Summer of ' 42 , only Jerry Houser and Gary Grimes returned for prominent roles , with Oliver Conant making two brief appearances
totaling less than two minutes of screen time . Jennifer O'Neill did not appear in the film at all , nor was the character of Dorothy mentioned . The film is
noted for featuring a young , slim John Candy briefly appearing in his first film role .
</item 1>

<item 2>
Summer of '42
Archived from the original on January 29 , 2009 . Jump up ^ Jennifer O'Neill in 2002 tv-now.com Retrieved August 11 , 2006 Archived August 29 , 2006 , at the
Wayback Machine . Jump up ^ Theatermania.com , Starry , Starry Morning : Charles Nelson 's Casts and Forecasts . Retrieved September 3 , 2007 Jump up ^ Summer
of ' 42 Plus Twenty usatoday.com . Retrieved July 6 , 2006 . External links ( edit ) www.hermanraucher.com Summer of ' 42 on IMDb Summer of ' 42 at the TCM
Movie Database Summer of ' 42 by Andy Williamson -- The Wordslinger dated April 14 ,
</item 2>

<item 3>
Summer of '42
Retrieved August 20 , 2016 . Jump up ^ Rotten Tomatoes : Class of ' 44 rottentomatoes.com Retrieved August 11 , 2006 Jump up ^ Timeout Film Review : Class of '
44 timeout.com Retrieved August 11 , 2006 , Jump up ^ Channel 4 Film Reviews : Class of ' 44 channel4.com Retrieved August 11 , 2006 Jump up ^ New York Times
Film Review : Class of ' 44 nytimes.com Retrieved August 11 , 2006 Jump up ^ Summer of ' 69 lyrics explained by co-author Archived 2006 - 06 - 28 at the Wayback
Machine . jimvallance.com Retrieved July 6 , 2006 . Jump up ^ Brooks , Garth ; Alger , Pat ; Mahl - Brooks , Sandy ( 1992 ) . `` That Summer '' . Major Bob
Music / Warner - Chappell Publications . Archived from the original on January 29 , 2009 .
</item 3>

<item 4>
Summer of '42
On this point , Raucher said in May 2002 that his ten percent of the gross , in addition to royalties from book sales , `` has paid bills ever since . '' As
well as being a commercial success , Summer of ' 42 also received rave critical reviews . It went on to be nominated for over a dozen awards , including Golden
Globe Awards for `` Best Motion Picture -- Drama '' and `` Best Director '' , and five Academy Award nominations for Best Original Music Score , Best
Cinematography , Best Editing , Best Writing - Story and Best Screenplay . Ultimately , the film won two awards : the 1972 44th Academy Awards Oscar for
Original Dramatic Score , and the 1971 BAFTA Anthony Asquith Award for Film Music , both to Michel Legrand . It counted among its fans Stanley Kubrick , who had
the film play on a television in a scene in The Shining .
</item 4>

<item 5>
Summer of '42
The film was directed by Robert Mulligan , and starred Gary Grimes as Hermie , Jerry Houser as his best friend Oscy , Oliver Conant as their nerdy young friend
Benjie , Jennifer O'Neill as Hermie 's mysterious love interest , and Katherine Allentuck and Christopher Norris as a pair of girls whom Hermie and Oscy attempt
to seduce . Mulligan also has an uncredited role as the voice of the adult Hermie . Maureen Stapleton ( Allentuck 's real - life mother ) also appears in a
small , uncredited voice role ( calling after Hermie as he leaves the house in an early scene , and after he enters his room in a later scene ) . Raucher 's
novelization of his screenplay of the same name was released prior to the film 's release and became a runaway bestseller , to the point that audiences lost
sight of the fact that the book was based on the film and not vice versa .
</item 5>

<item 6>
Summer of '42
Alternate sequel ( edit ) In 2002 , O'Neill claimed to have obtained the rights to make a sequel to Summer of ' 42 , based on a short story she wrote , which
took place in an alternate reality where Herman Raucher had a son and divorced his wife , went back to Nantucket in 1962 with a still - living Oscar Seltzer ,
and encountered Dorothy again and married her . As of 2017 , this project -- which O'Neill had hoped to produce with Lifetime television -- has not been
realized , and it is unknown whether O'Neill is still attempting to get it produced , or if Raucher consented to its production . See also ( edit ) List of
American films of 1971 References ( edit ) Jump up ^ `` SUMMER OF ' 42 ( X ) '' . British Board of Film Classification . 1971 - 04 - 15 . Retrieved 2013 - 02 -
06 . Jump up ^ `` Summer of ' 42 , Box Office Information '' . The Numbers . Retrieved January 12 , 2012 . ^ Jump up to : Park , Louis Hillary ( May 2002 ) .
</item 6>

<item 7>
Summer of '42
2 '' . On the Happy Days 30th Anniversary Show it was actually a Drama called New Family In Town based on Summer Of ' 42 which was one of the most popular
Movies at that time . Remakes ( edit ) In the years since the film 's release , Warner Bros. has attempted to buy back Raucher 's ten percent of the film as
well as his rights to the story so it could be remade ; Raucher has consistently declined . The 1988 film Stealing Home has numerous similarities to both Summer
of ' 42 and Class of ' 44 , with several incidents ( most notably a subplot dealing with the premature death of the protagonist 's father and the protagonist 's
response to it ) appearing to have been directly lifted from Raucher 's own life ; Jennifer O'Neill stated in 2002 she believes `` Home '' was an attempted
remake of `` Summer '' . Off - Broadway musical ( edit ) In 2001 , Raucher consented to the film being made into an off Broadway musical play .
</item 7>

<item 8>
Summer of '42
The 1973 song `` Summer ( The First Time ) '' by Bobby Goldsboro has almost exactly the same subject and apparent setting , although there is no direct credited
link . Bryan Adams has , however , credited the film as being a partial inspiration for his 1985 hit `` Summer of ' 69 '' . Garth Brooks ' 1993 hit `` That
Summer '' features a similar story of a coming - of - age male in a romance with an older female . Film and television ( edit ) In Stanley Kubrick 's 1980 film
version of Stephen King 's The Shining , Wendy ( Shelley Duvall ) is shown watching Summer of ' 42 on television ( a brief clip of the scene featuring Hermie
helping Dorothy bring her groceries in the house is playing on the television in the background during the scene ) . An episode of the 1970s sitcom Happy Days
was loosely based upon Summer of ' 42 , with Richie Cunningham befriending a Korean War widow . The film 's title formed the basis of a Season 7 episode of The
Simpsons , `` Summer of 4 Ft. 2 '' .
</item 8>

<item 9>
Summer of '42
When casting for the role of Dorothy , Warner Bros. declined to audition any actresses younger than the age of 30 ; Jennifer O'Neill 's agent , who had
developed a fondness for the script , convinced the studio to audition his client , who was only 22 at the time . O'Neill auditioned for the role , albeit
hesitantly , not wanting to perform any nude scenes . O'Neill got the role and Mulligan agreed to find a way to make the film work without blatant nudity .
Nantucket Island was too far modernized in 1970 to be convincingly transformed to resemble an early 1940s resort , so production was taken to Mendocino ,
California , on the West Coast of the US . Shooting took place over eight weeks , during which O'Neill was sequestered from the three boys cast as `` The
Terrible Trio , '' in order to ensure that they did not become close and ruin the sense of awkwardness and distance that their characters felt towards Dorothy .
Production ran smoothly , finishing on schedule . After production , Warner Bros. , still wary about the film only being a minor success , asked Raucher to
adapt his script into a book .
</item 9>

<item 10>
Summer of '42
Summer of ' 42 - wikipedia Summer of ' 42 Jump to : navigation , search Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard
A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand
Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104
minutes Country United States Language English Budget $1 million Box office $32,063,634 Summer of ' 42 is a 1971 American coming - of - age comedy - drama film
based on the memoirs of screenwriter Herman Raucher . It tells the story of how Raucher , in his early teens on his 1942 summer vacation on Nantucket Island (
off the coast of Cape Cod ) , embarks on a one - sided romance with a young woman , Dorothy , whose husband had gone off to fight in World War II .
</item 10>

<item 11>
Summer of '42
During the course of writing the screenplay , Raucher came to the realization that despite growing up with Oscy and having bonded with him through their
formative years , the two had never really had any meaningful conversations or gotten to know one another on a more personal level . Instead , Raucher decided
to focus on the first major adult experience of his life , that of falling in love for the first time . The woman ( named Dorothy , like her screen counterpart
) was a fellow vacationer on the island whom the 14 - year old Raucher had befriended one day when he helped her carry groceries home ; he became a friend of
her and her husband and helped her with chores after her husband was called to fight in World War II . On the night memorialized in the film , Raucher randomly
came to visit her , unaware his arrival was just minutes after she received notification of her husband 's death . She was confused and upset , had been
drinking heavily , and repeatedly called Raucher by her husband 's name . Although both ultimately disrobed , contrary to popular opinion , sexual intercourse
did not occur .
</item 11>

<item 12>
Summer of '42
Massachusetts Warner Bros. films Hidden categories : Webarchive template wayback links Film articles using image size parameter Articles to be expanded from
June 2017 All articles to be expanded Articles using small message boxes Articles with hAudio microformats Music infoboxes with deprecated parameters Featured
articles Talk Contents About Wikipedia Català Deutsch Español فارسی Français Italiano 日本 語 Polski Português Srpskohrvatski / српскохрватски Svenska Türkçe Edit
links This page was last edited on 5 October 2017 , at 13 : 44 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation ,
Inc. , a non-profit organization . About Wikipedia
</item 12>

<item 13>
Summer of '42
Cast ( edit ) Jennifer O'Neill as Dorothy Gary Grimes as Hermie Jerry Houser as Oscy Oliver Conant as Benjie Katherine Allentuck as Aggie Christopher Norris as
Miriam Lou Frizzell as Druggist Robert Mulligan ( uncredited voice ) as Narrator / Older Herman Raucher Walter Scott ( uncredited ) as Dorothy 's husband
Maureen Stapleton ( uncredited voice ) as Hermie 's Mother Production ( edit ) Herman Raucher wrote the film script in the 1950s during his tenure as a
television writer , but `` could n't give it away . '' In the 1960s , he met Robert Mulligan , best known for directing To Kill a Mockingbird . Raucher showed
Mulligan the script , and Mulligan took it to Warner Bros. , where Mulligan argued the film could be shot for the relatively low price of $1 million , and
Warner approved it . They had so little faith in the film becoming a box - office success , though , they shied from paying Raucher outright for the script ,
instead promising him ten percent of the gross . When casting for the role of Dorothy , Warner Bros.
</item 13>

<item 14>
Summer of '42
On the Billboard 200 , it debuted on 9 / 11 / 1971 and peaked at # 52 on 11 / 20 / 1971 . Summer of ' 42 : Original Motion Picture Score No . Title Length 1 .
`` Summer of ' 42 ( Main Theme ) '' 3 : 51 2 . `` Summer Song '' 4 : 21 3 . `` The Bacchanal '' 1 : 48 4 . `` Lonely Two '' 2 : 04 5 . `` The Danger '' 2 : 13 6
. `` Montage : But Not Picasso / Full Awakening '' 3 : 32 7 . `` High I.Q '' 2 : 11 8 . `` The Summer Knows '' 1 : 47 9 . `` The Entrance to Reality '' 3 : 04
10 . `` La Guerre '' 3 : 15 11 . `` Los Manos de Muerto '' 3 : 29 12 . `` Awakening Awareness '' 2 : 26 13 .
</item 14>

<item 15>
Summer of '42
wikipedia.org/w/index.php?title=Summer_of_%2742&oldid=803913855 '' Categories : 1971 films English - language films 1970s comedy - drama films 1970s coming - of
- age films 1970s teen films American biographical films American comedy - drama films American coming - of - age films American films Film scores by Michel
Legrand Films about vacationing Films about virginity Films directed by Robert Mulligan Films set in 1942 Films set in Massachusetts Films set on beaches Films
set on islands Films set on the home front during World War II Films that won the Best Original Score Academy Award Nantucket , Massachusetts Warner Bros.
</item 15>

<item 16>
Summer of '42
Retrieved September 3 , 2010 . Jump up ^ Internet Movie Database : Summer of ' 42 Business Data IMDb.com Retrieved July 3 , 2006 . Jump up ^ `` Summer of ' 42 (
1971 ) -- Misc Notes '' . TCM.com . Retrieved February 8 , 2012 . Jump up ^ `` AFI 's 100 Years ... 100 Passions Nominees '' ( PDF ) . Retrieved August 20 ,
2016 . Jump up ^ `` AFI 's 100 Years of Film Scores Nominees '' ( PDF ) . Retrieved August 20 , 2016 .
</item 16>

<item 17>
Summer of '42
The film met with poor critical reviews ; the only three reviews available at Rotten Tomatoes are resoundingly negative , with Channel 4 calling it `` a big
disappointment , '' and The New York Times stating `` The only things worth attention in ' Class of ' 44 are the period details , '' and `` ' Class of ' 44 '
seems less like a movie than 95 minutes of animated wallpaper . '' Soundtrack ( edit ) Summer of ' 42 : Original Motion Picture Score Soundtrack album by Michel
Legrand Released 1971 Label Warner Bros. Records The film 's soundtrack consists almost entirely of compositions by Michel Legrand , many of which are variants
upon `` The Summer Knows '' , the film 's theme . Lyrics are by Marilyn and Alan Bergman . Because the complete score runs just under 17 minutes , only the
first and eighth tracks on the album are from Summer of ' 42 ; the rest of the music is taken from Legrand 's score for 1969 's The Picasso Summer . In addition
to Legrand 's scoring , the film also features the song `` Hold Tight '' by The Andrews Sisters and the theme from Now , Voyager .
</item 17>

<item 18>
Summer of '42
In a 2002 Scripps Treasure Coast Publishing interview , Raucher lamented never hearing from her again and expressed his hope that she was still alive . Raucher
's novelization of the screenplay , with the dedication , `` To those I love , past and present , '' serves more as the tribute to Seltzer that he had intended
the film to be , with the focus of the book being more on the two boys ' relationship than Raucher 's relationship with Dorothy . Consequently , the book also
mentions Seltzer 's death , which is absent from the film adaptation . Reception and awards ( edit ) This section needs expansion . You can help by adding to it
. ( June 2017 ) The film became a blockbuster upon its release , grossing over $32 million , making it the sixth highest - grossing film of 1971 and one of the
most successful films in history , with an expense - to - profit ratio of 1 : 32 ; beyond that , it is estimated video rentals and purchases in the United
States since the 1980s have produced an additional $20.5 million .
</item 18>

<item 19>
Summer of '42
Though a pop culture phenomenon in the first half of the 1970s , the novelization went out of print and slipped into obscurity throughout the next two decades
until a Broadway adaptation in 2001 brought it back into the public light and prompted Barnes & Noble to acquire the publishing rights to the book . Contents (
hide ) 1 Plot 2 Cast 3 Production 4 Factual basis 5 Reception and awards 6 Sequel 7 Soundtrack 8 Cultural impact 8.1 Music 8.2 Film and television 8.3 Remakes
8.4 Off - Broadway musical 8.5 Alternate sequel 9 See also 10 References 11 External links Plot ( edit ) The film opens with a series of still photographs
appearing over melancholic music , representing the abstract memories of the unseen Herman Raucher , now a middle - aged man . We then hear Raucher recalling
the summer he spent on the island in 1942 . The film flashes back to a day that then 15 - year - old `` Hermie '' and his friends -- jock Oscy and introverted
nerd Benjie -- spent playing on the beach .
</item 19>

<item 20>
Summer of '42
2008 ( hide ) Films directed by Robert Mulligan Fear Strikes Out ( 1957 ) The Rat Race ( 1960 ) The Great Impostor ( 1961 ) Come September ( 1961 ) The Spiral
Road ( 1962 ) To Kill a Mockingbird ( 1962 ) Love with the Proper Stranger ( 1963 ) Baby the Rain Must Fall ( 1965 ) Inside Daisy Clover ( 1965 ) Up the Down
Staircase ( 1967 ) The Stalking Moon ( 1968 ) The Pursuit of Happiness ( 1971 ) Summer of ' 42 ( 1971 ) The Other ( 1972 ) The Nickel Ride ( 1974 )
Bloodbrothers ( 1978 ) Same Time , Next Year ( 1978 ) Kiss Me Goodbye ( 1982 ) Clara 's Heart ( 1988 ) The Man in the Moon ( 1991 ) Retrieved from ``
https://en.wikipedia.org/w/index.
</item 20>
=== END ITEM id=31a61d317359c141 ===

=== ITEM id=d4951d725e0f43a8 ===
Gold sentences and facts:
Sentence 0: Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.
  Fact 0.0: Kim Dong-jun's Hangul name is 김동준.
  Fact 0.1: Kim Dong-jun's Hanja name is 金桐俊.
  Fact 0.2: Kim Dong-jun was born February 11, 1992.
  Fact 0.3: Kim Dong-jun is a South Korean singer.
  Fact 0.4: Kim Dong-jun is a South Korean actor.
Sentence 1: Charlie Harper (born David Charles Perez, 25 May 1944, Hackney, London) is a British singer and songwriter.
  Fact 1.0: Charlie Harper was born David Charles Perez.
  Fact 1.1: Charlie Harper was born on 25 May 1944.
  Fact 1.2: Charlie Harper was born in Hackney, London.
  Fact 1.3: Charlie Harper is a British singer.
  Fact 1.4: Charlie Harper is a British songwriter.

Retrieved items:
<item 1>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 1>

<item 2>
Charlie Harper (singer)
Charlie Harper (born David Charles Perez, 25 May 1944, Hackney, London) is a British singer and songwriter.

 He is best known as the lead singer from the punk band U.K. Subs.
</item 2>

<item 3>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 3>

<item 4>
Kim Dong-jun
Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.

 He is a member of the South Korean boyband and its sub-group ZE:A Five and ZE:A J.
</item 4>

<item 5>
Tom Johnston (musician)
Charles Thomas "Tom" Johnston (born August 15, 1948) is an American musician.

 He is a guitarist and vocalist, known principally as a founder, guitarist, lead vocalist and songwriter for the rock group The Doobie Brothers, as well as for
his own solo career.

 His off-and-on career with The Doobie Brothers spans more than 40 years, during which time the band exhibited numerous successful styles.
</item 5>

<item 6>
Gunnar Nelson (musician)
Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
</item 6>

<item 7>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 7>

<item 8>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 8>

<item 9>
Eunhyuk
Lee Hyuk-jae (born April 4, 1986), better known by his stage name Eunhyuk, is a South Korean singer-songwriter and actor.

 He is a member of the South Korean boy group Super Junior and their subgroups, Super Junior-T and Super Junior-H.

 In 2011, he joined Super Junior's Mandopop subgroup, Super Junior-M and the duo Donghae & Eunhyuk; active in China and Japan respectively.
</item 9>

<item 10>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 10>

<item 11>
As One (musical duo)
As One () is a South Korean R&B duo consisting of Korean-American singers Lee Min-young (known as Lee Min) and Chae Da-hee (known as Crystal).

 They are signed to record label Brand New Music.
</item 11>

<item 12>
Phil Driscoll
Phil Driscoll (born November 9, 1947) is a trumpeter, singer, composer, and producer.

 He performs in varying music genres and styles which include rock and roll, rhythm and blues, and patriotic music, and is best known for his work in Christian
music and his longterm Christian ministry.

 In 1985, Driscoll won the Grammy Award for Best Gospel Performance – Duo/Group for a duet with Debby Boone on "Keep the Flame Burning", and he has been
nominated for three additional Grammys, two for Best Gospel Performance – Male and one for Best Gospel/Pop Album.

 He has also won three Dove Awards for his music, and the 1999 Christian Country Music Association Award for Best Musician.

 In 2006, Driscoll was found guilty on 2 counts of tax evasion and one count of conspiracy, and was sentenced to serve one year in Federal prison, beginning on
March 14, 2007.
</item 12>

<item 13>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 13>

<item 14>
Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Super Junior-D&E, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 14>

<item 15>
Kim Dong-jun (footballer)
Kim Dong-jun (Korean: 김동준 , born 19 December 1994) is a South Korean footballer who plays as a goalkeeper for Yonsei University and South Korea national team.
</item 15>

<item 16>
Lonesome Pine Fiddlers
In 1954, Charlie did a session, playing lead guitar, with the Stanley Brothers and also another one on RCA with the Fiddlers, although he was not otherwise
working with them at the time.

 He also worked briefly as a sideman with the Osborne Brothers, although he did not record with them.

 By 1958, Charlie (electric lead guitar) and his wife, Lee (electric bass), had rejoined Ezra and Curly Ray in the Lonesome Pine Fiddlers, who were
experimenting with a more modern sound and working a TV show in Huntington, West Virginia, in addition to daily radio in Pikeville.

 In his later years, Charlie was with the Stanley Brothers.

 Curly Ray also played with the Stanley Brothers at a different time as their fiddler.

 Curly Ray was one of the best fiddlers in Bluegrass.

 This most talented family of musicians were the best, surpassed by none.
</item 16>

<item 17>
List of songs written by Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Donghae & Eunhyuk, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 17>

<item 18>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 18>

<item 19>
Karaoke Star Jr.
Karaoke Star Jr. is a reality television show for children that airs on YTV and CMT.

 This show is just like the show Karaoke Star, except it features kids instead of adults.

 It is hosted by Paul McGuire (CMT) and Phil Guerrero (YTV).

 The purpose of the show is to discover Canada's first ever Karaoke Star Jr.

 The show premiered on YTV and CMT on March 16, 2009 at 7pm ET.

 New episodes of the show now air every Monday on these stations.

 Jamiee is the winner from the first season.
</item 19>

<item 20>
Nangnangnangnang
"Nangnangnangnang" is the eleventh-season premiere of the comedy series "Two and a Half Men" and the first appearance of Amber Tamblyn as Charlie Harper's
estranged daughter, Jenny.

 The episode aired on September 26, 2013.
</item 20>
=== END ITEM id=d4951d725e0f43a8 ===

=== ITEM id=ceaa3894244602da ===
Gold sentences and facts:
Sentence 0: Ionolyce is a small genus of butterflies in the family Lycaenidae.
  Fact 0.0: Ionolyce is a small genus of butterflies.
  Fact 0.1: Ionolyce is in the family Lycaenidae.
Sentence 1:  "I. helicon" is widespread in the Indoaustralasian region (India to the Malay Archipelago.
  Fact 1.0: I. helicon is widespread in the Indoaustralasian region.
  Fact 1.1: I. helicon is widespread from India to the Malay Archipelago.
Sentence 2: India lies on the Indian Plate, the northern portion of the Indo-Australian Plate, whose continental crust forms the Indian subcontinent.
  Fact 2.0: India lies on the Indian Plate.
  Fact 2.1: The Indian Plate is the northern portion of the Indo-Australian Plate.
  Fact 2.2: The continental crust of the Indian Plate forms the Indian subcontinent.
Sentence 3:  It is the seventh-largest country in the world, with a total area of 3287263 km2 .
  Fact 3.0: India is the seventh-largest country in the world.
  Fact 3.1: India has a total area of 3287263 km2.

Retrieved items:
<item 1>
India
India, officially the Republic of India ("Bhārat Gaṇarājya"), is a country in South Asia.

 It is the seventh-largest country by area, the second-most populous country (with over 1.2 billion people), and the most populous democracy in the world.

 It is bounded by the Indian Ocean on the south, the Arabian Sea on the southwest, and the Bay of Bengal on the southeast.

 It shares land borders with Pakistan to the west; China, Nepal, and Bhutan to the northeast; and Myanmar (Burma) and Bangladesh to the east.

 In the Indian Ocean, India is in the vicinity of Sri Lanka and the Maldives.

 India's Andaman and Nicobar Islands share a maritime border with Thailand and Indonesia.
</item 1>

<item 2>
Consul fabius
Consul fabius, the tiger leafwing, is the most common and well known species of the genus "Consul" of subfamily Charaxinae in the brush-footed butterfly family
(Nymphalidae).

 It is found all over the Neotropics.
</item 2>

<item 3>
Aulacodes templalis
Aulacodes templalis is a moth in the Crambidae family.

 It was described by Schaus in 1906.

 It is found in Brazil.
</item 3>

<item 4>
Aulacodes traversalis
Aulacodes traversalis is a moth in the Crambidae family.

 It was described by Harrison Gray Dyar Jr. in 1914.

 It is found in Panama.
</item 4>

<item 5>
Common brown leafhopper
The common brown leafhopper, "Orosius orientalis" (Matsumura) (Hemiptera: Cicadellidae) is one of the most common species of Australian leafhoppers with a very
wide host range.

 It is an important vector of several viruses and phytoplasmas worldwide.

 In Australia, phytoplasmas vectored by "O. orientalis" cause a range of economically important diseases including legume little leaf, tomato big bud, lucerne
witches broom, potato purple top wilt, Australian lucerne and is a possible vector of Australian grapevine yellows.

 "O. orientalis" also transmits Tobacco yellow dwarf virus (TYDV genus Mastrevirus, family Geminiviridae) to beans, causing bean summer death disease and to
tobacco, causing tobacco yellow dwarf disease.
</item 5>

<item 6>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 6>

<item 7>
The text covers several flowering plants. Pterostyrax is a four-species East Asian genus of deciduous shrubs and small trees; P. hispidus grows to 15 m and
bears fragrant white summer flowers. Styrax comprises about 130 shrubs and trees, mostly from Asia; its resin, benzoin, is used in perfume, incense, flavoring,
and medicine. Listed Styrax species are native to Malaysia, Singapore, Vietnam, and Peru;
</item 7>

<item 8>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 8>

<item 9>
Kallima paralekta
Kallima paralekta, the Indian leafwing or Malayan leafwing, is a species of brush-footed butterfly of the genus "Kallima".

 Despite its common names, it is not found in India or Malaysia, but is endemic to Java and Sumatra of Indonesia.

 Like other members of its genus, it is remarkable for its strong resemblance to a dead leaf when its wings are folded.

 It was one of the species encountered by the British naturalist Alfred Russel Wallace in his travels in maritime Southeast Asia.

 It is mentioned in his famous 19th-century work "The Malay Archipelago" as one of the best examples of protective camouflage achieved through natural
selection.
</item 9>

<item 10>
Aulacodes peribocalis
Aulacodes peribocalis is a moth in the Crambidae family.

 It was described by Walker in 1859.

 It is found in Yemen and India.
</item 10>

<item 11>
An encyclopedia-style collection covers deer and other wildlife, noting habitats, ranges, traits, and conservation status: Sri Lankan sambar are exceptionally
large; moose are solitary northern browsers; several Asian deer are threatened, while Indian muntjac is least concern. It also mentions the Calypso
fish-identification database, wild boar, and black bull. Other entries describe the Umba River and Babati; Ovambo, Oku, and Ewe peoples; Hawaiian muumuus
</item 11>

<item 12>
The entries cover diverse taxa and concepts: butterflies (Mormon metalmark, tiger leafwing, Indian/Malayan leafwing, and Ionolyce blues), moths (three Aulacodes
species and the pale western cutworm), birds (ground jays, honeyguides, black terns), and other organisms. They note habitats, ranges, diets, camouflage, and
ecological roles. Also described are sand tampan ticks, midge orchids, Cretaceous herbivorous
</item 12>

<item 13>
The material surveys wildlife and ecological traits, including butterflies, moths, birds, ticks, orchids, and Cretaceous herbivores; restaurant chains spanning
global fast food and regional cuisines; and hot sauces from Valentina and Tabasco to Puerto Rican pique. It also covers apple dumplings, mulling spices, Finnish
Christmas traditions, and cocktails such as Flaming Volcano and Blue Lagoon, noting the spectacle of flaming drinks.
</item 13>

<item 14>
Leycesteria formosa
Leycesteria formosa (Himalayan honeysuckle, flowering nutmeg, Himalaya nutmeg or pheasant berry) is a deciduous shrub in the family Caprifoliaceae, native to
the Himalaya and southwestern China.

 It is considered a noxious invasive species in Australia, New Zealand, the neighboring islands of Micronesia, and some other places.
</item 14>

<item 15>
White-bellied musk deer
The White-bellied musk deer or Himalayan musk deer ("Moschus leucogaster") is a musk deer species occurring in the Himalayas of Nepal, Bhutan, India, Pakistan
and China.

 It is listed as endangered by the IUCN because of overexploitation resulting in a probable serious population decline.
</item 15>

<item 16>
Ionolyce
Ionolyce is a small genus of butterflies in the family Lycaenidae.

 "I. helicon" is widespread in the Indoaustralasian region (India to the Malay Archipelago.

 "I selkon"and "I.brunnescens" are both endemic to the Solomon Islands.
</item 16>

<item 17>
Psychopsis
Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.

 It was formerly included in the massively paraphyletic "wastebin genus" "Oncidium".

 The genus as a whole is commonly called butterfly orchids, but some species of other orchid genera are also called thus.
</item 17>

<item 18>
Ornithodoros savignyi
Ornithodoros savignyi aka Sand tampan or African eyed tampan or Kalahari sand tampan, is one of some 37 species in the genus "Ornithodoros" and is a soft tick
with a leathery, mammillated integument, causing paralysis and tampan toxicosis, two unrelated conditions.

 The sand tampan is an ectoparasite on humans, their livestock and wild animals, including birds and bats.

 Occurring in semi-desert areas of Africa, Saudi Arabia and other parts of the Persian Gulf, India, Sri Lanka and into Asia, it is able to survive for lengthy
periods without feeding, spending most of its life burrowed under sand or loose soil, often in wait for animals that rest or sleep under trees or in the lee of
rocks, but also in places where people or their animals congregate such as marketplaces, places of worship, cattle kraals and village squares.

 The timing of its activity is geared to coincide with that of potential hosts, but hot sunny conditions are usually avoided.
</item 18>

<item 19>
A botanical survey covers African Huernia, whose carrion-scented flowers attract flies; Asian water vegetable Oenanthe javanica; and many plant genera,
families, and species, with California botanist Samuel Parish commemorated in plant names. Nepenthes comprises about 150 Old World tropical pitcher plants,
especially diverse in Borneo, Sumatra, and the Philippines; monkeys drink pitcher rainwater, and several Bornean species and hybrids are noted. Other highlights
include a
</item 19>

<item 20>
An encyclopedia-style collection spans plant biology, ecology, wildlife, food, and culture. It covers herbicides (imazapyr and HPPD inhibitors), plant defenses
and diversity, Huernia’s fly-attracting flowers, Oenanthe javanica, and Nepenthes pitcher plants, especially in Southeast Asia. Wildlife entries include
butterflies, birds, ticks, and deer, from large Sri Lankan sambar to threatened Asian species. Other topics include global and regional restaurants, hot sauces
</item 20>
=== END ITEM id=ceaa3894244602da ===

=== ITEM id=949d7d8e2eb61c23 ===
Gold sentences and facts:
Sentence 0: The film is based loosely on Eminem 's actual upbringing , and follows white rapper B - Rabbit ( Eminem ) and his attempt to launch a career in a genre dominated by African - Americans . The title is derived from 8 Mile Road , the highway between the predominantly black city of Detroit and Wayne County and the predominantly White Oakland County and Macomb County suburbs . It was filmed mostly on location .
  Fact 0.0: The film is based loosely on Eminem's actual upbringing.
  Fact 0.1: The film follows white rapper B-Rabbit (Eminem).
  Fact 0.2: B-Rabbit (Eminem) attempts to launch a career in a genre dominated by African-Americans.
  Fact 0.3: The title of the film is derived from 8 Mile Road.
  Fact 0.4: 8 Mile Road is the highway between the predominantly black city of Detroit and Wayne County.
  Fact 0.5: 8 Mile Road is the highway between the predominantly White Oakland County and Macomb County suburbs.
  Fact 0.6: The film was filmed mostly on location.

Retrieved items:
<item 1>
8 Mile (film)
8 Mile ( film ) - wikipedia 8 Mile ( film ) Jump to : navigation , search 8 Mile Theatrical release poster Directed by Curtis Hanson Produced by Curtis Hanson
Brian Grazer Jimmy Iovine Written by Scott Silver Starring Eminem Kim Basinger Brittany Murphy Mekhi Phifer Music by Eminem Cinematography Rodrigo Prieto Edited
by Jay Rabinowitz Production company Imagine Entertainment Distributed by Universal Pictures Release date November 8 , 2002 ( 2002 - 11 - 08 ) Running time 110
minutes Country United States Language English Budget $41 million Box office $242.9 million 8 Mile is a 2002 American hip hop drama film written by Scott Silver
, directed by Curtis Hanson , and starring Eminem , Mekhi Phifer , Brittany Murphy , Michael Shannon , and Kim Basinger . The film is based loosely on Eminem 's
actual upbringing , and follows white rapper B - Rabbit ( Eminem ) and his attempt to launch a career in a genre dominated by African - Americans .
</item 1>

<item 2>
8 Mile (film)
`` ' 8 Mile ' DVD 's going far '' . Variety . Retrieved 2011 - 09 - 20 . Jump up ^ `` Eminem Stars in ' 8 MILE ' Coming to DVD and VHS March 18 , 2003 '' . PR
Newswire. 2003 - 01 - 30 . Retrieved 2011 - 09 - 20 . Jump up ^ `` 8 Mile Movie Reviews '' . Rotten Tomatoes . Archived from the original on 2008 - 07 - 30 .
Retrieved 2008 - 07 - 30 . Jump up ^ `` 8 Mile '' . Metacritic . Retrieved 15 September 2016 . Jump up ^ `` Box Office Prophets : Box Office Report for November
8 - 10 , 2002 '' . Box Office Prophets . Retrieved 15 September 2016 . Jump up ^ `` 8 Mile '' . Chicago Sun - Times . Retrieved 2011 - 02 - 27 .
</item 2>

<item 3>
8 Mile (film)
In all rounds of the rap battle , Jimmy has to compete against one member of `` the Leaders . '' After winning the first two rounds , he has to challenge Papa
Doc . He wins by exposing his opponent 's weaknesses as well as his own . With nothing to say in rebuttal , Papa Doc hands the microphone back to Future ,
embarrassed . After being congratulated by Alex and his friends , Jimmy is offered a position by Future , hosting battles at The Shelter . Jimmy declines ,
saying he has to get back to work and to find success his own way . Cast ( edit ) Eminem as Jimmy `` B - Rabbit '' Smith , Jr .
</item 3>

<item 4>
*8 Mile* is a 2002 American hip-hop musical drama directed by Curtis Hanson, set in 1995 Detroit and starring Eminem. Its song “Lose Yourself,” written by
Eminem and Luis Resto, won the Academy Award for Best Original Song and ranked #93 on AFI’s 100 Years…100 Songs; the film was nominated for AFI’s 100 Years…100
Cheers. It was filmed in Michigan and centers on music, race, and family.
</item 4>

<item 5>
*8 Mile* received generally favorable reviews: Metacritic scored it 77/100 from 38 critics, and opening-weekend audiences gave it a B+, rising to an A among
viewers under 21. Critics praised Eminem’s convincing performance and screen presence, the film’s emotional depth, and its connection to his life and music.
Ebert and Roeper recommended it, though Roeper felt Kim Basinger was miscast; Peter Travers called it a genuine cinematic event.
</item 5>

<item 6>
8 Mile (film)
At work one day when on lunch break , Jimmy witnesses a rap battle in which an employee insults a gay co-worker , Paul . Jimmy joins the battle and defends Paul
. Alex is impressed by Jimmy 's actions ; they have sex in the factory . Wink arranges for Jimmy to meet with producers at a recording studio , but Jimmy finds
Wink and Alex engaging in intercourse . Enraged , Jimmy attacks Wink as Alex tries to break up their altercation . In retaliation , Wink and the Leaders of the
Free World assault Jimmy outside his mother 's trailer . The leader of the gang , Papa Doc , holds Jimmy at gunpoint , threatening to kill him before being
dissuaded by Wink . Jimmy 's best friend and battle host , Future , pushes him to get revenge by competing against the Leaders of the Free World at the next rap
battle . However , Jimmy 's late - night shift conflicts with the timing of the next battle tournament . A goodbye visit from Alex , who is moving to New York ,
changes his mind about competing , and Paul agrees to cover his shift at work as a favor while Jimmy goes to the battle .
</item 6>

<item 7>
8 Mile (film)
Ronnie Specter , Matiki Anoff MTV Movie Awards Best Movie Nominated 8 Mile Best Male Performance Won Eminem Breakthrough Male Performance Won Eminem Online Film
Critics Society Awards Best Breakthrough Performance Nominated Eminem Phoenix Film Critics Society Awards Best Original Song -- Lose Yourself Nominated Eminem
Satellite Awards Best Original Song -- Lose Yourself Nominated Eminem Teen Choice Awards Choice Movie : Drama Nominated 8 Mile Choice Movie Actor : Drama Won
Eminem Choice Movie : Male Breakout Star Won Eminem Choice Crossover Artist Nominated Eminem Choice Movie : Liplock Nominated Eminem and Brittany Murphy World
Soundtrack Awards Best Original Song Written for a Film -- Lose Yourself Nominated Eminem ASCAP Awards Most Performed Song from a Motion Picture -- Lose
Yourself Won Eminem Grammy Award Grammy Award for Record of the Year -- Lose Yourself Nominated Eminem Grammy Award for Song of the Year -- Lose Yourself
Nominated Jeff Bass , Eminem & Luis Resto Grammy Award for Best Rap Song -- Lose Yourself Won Jeff Bass , Eminem & Luis Resto Grammy Award for Best Male Rap
Solo Performance -- Lose Yourself Won Eminem Grammy Award for Best Song Written for Visual Media -- Lose Yourself Nominated Jeff Bass ,
</item 7>

<item 8>
8 Mile (film)
Mekhi Phifer as Future , Jimmy 's closest friend and the rap battle host Brittany Murphy as Alex Latourno , Jimmy 's love interest Kim Basinger as Stephanie ,
Jimmy and Lily 's mother Anthony Mackie as Papa Doc Michael Shannon as Greg Buehl , Stephanie 's boyfriend Eugene Byrd as Wink Evan Jones as Cheddar Bob , Jimmy
's friend Omar Benson Miller as Sol George , Jimmy 's friend and Iz 's brother De'Angelo Wilson as DJ Iz , Jimmy 's friend and Sol 's brother Taryn Manning as
Janeane , Jimmy 's ex-girlfriend Proof as Lil ' Tic Xzibit as Mike ( Male Lunch Truck Rapper ) Craig Chandler as Paul Obie Trice as Male parking lot rapper
Chloe Greenfield as Lily , Jimmy 's sister John Singleton as Bouncer Miz Korona as Vanessa ( Female Lunch Truck Rapper ) Brandon T. Jackson ( uncredited ) as a
Chin Tiki club - foe Music ( edit ) Main article : Music from and Inspired by the Motion Picture 8 Mile Music from and Inspired by the Motion Picture 8 Mile is
the soundtrack to 8 Mile .
</item 8>

<item 9>
8 Mile (film)
American Film Institute . Retrieved 2016 - 08 - 14 . Jump up ^ `` AFI 's 100 Years ... 100 Cheers Nominees '' ( PDF ) . Retrieved 2016 - 08 - 14 . External
links ( edit ) Detroit portal Film portal 2000s portal Hip hop portal Eminem portal Wikiquote has quotations related to : 8 Mile Official website 8 Mile on IMDb
8 Mile at AllMovie 8 Mile at Box Office Mojo 8 Mile at Rotten Tomatoes 8 Mile at Metacritic Films directed by Curtis Hanson Sweet Kill ( 1973 ) The Little
Dragons ( 1979 ) Losin ' It ( 1983 ) The Children of Times Square ( 1986 ) The Bedroom Window ( 1987 ) Bad Influence ( 1990 ) The Hand That Rocks the Cradle (
1992 ) The River Wild ( 1994 ) L.A.
</item 9>

<item 10>
*8 Mile* earned praise for Curtis Hanson’s direction, its performances, and its final battle, compared to *Rocky*. It ranked among 2002’s best films in lists by
*The New York Observer*, *Time*, and *Rolling Stone*, and placed second on Billboard’s best hip-hop films list. The film received 32 award nominations and won
11. Eminem became the first hip-hop artist to win an Academy Award, taking Best Original Song for “Lose Yourself
</item 10>

<item 11>
8 Mile (film)
Eminem features on five tracks from the album . It was released under the Shady / Interscope label and spawned Eminem 's first number 1 US single `` Lose
Yourself '' . The album debuted at number one on the U.S. Billboard 200 Albums Chart that year with over 702,000 copies sold and 507,000 sold in the second week
also finishing the year as the fifth best - selling album of 2002 with US sales of 3.2 million , despite only two months of release . It also reached # 1 on the
UK Compilations Chart and the Australian ARIAnet Albums Chart . It also spawned a follow up soundtrack , More Music from 8 Mile , consisting of songs that
appear in 8 Mile that were current singles during the film 's time setting of 1995 . The album was also made in a clean edition removing most of the strong
profanity and violent content . Reception ( edit ) Box Office ( edit ) 8 Mile opened at # 1 with $51,240,555 in its opening weekend , the then second highest
opening for an R - rated movie in the U.S.
</item 11>

<item 12>
8 Mile (film)
The film would go on to gross $116,750,901 domestically , and $126,124,177 overseas for a total of $242,875,078 worldwide . The film 's final domestic gross
would hold the film at # 3 in Box Office Mojo 's `` Pop Star Debuts '' list , behind Austin Powers in Goldmember ( Beyoncé ) and The Bodyguard ( Whitney Houston
) . The 8 Mile DVD , which was released on March 18 , 2003 , generated $75 million in sales and rentals in its first week , making it the biggest DVD debut ever
for an R - rated movie and putting it in the all - time Top 10 for first week home video sales for a movie . A VHS version was also released on the same date .
Critical reception ( edit ) 8 Mile received positive reviews , with critics praising the music and Eminem 's performance . Review aggregator Rotten Tomatoes
reports the film is `` Certified Fresh '' , with 76 % of 206 professional critics giving the film a positive review and a rating average of 7.0 out of 10 .
</item 12>

<item 13>
8 Mile (film)
He praised Hanson 's directing and the performances , and compared the final battle with Papa Doc to the fight between Rocky Balboa and Apollo Creed in Rocky .
Top lists ( edit ) 8 Mile has been named in various year - end and all - time top lists : 2nd -- Billboard ( Erika Ramirez ) : Top 10 Best Hip - Hop Movies Ever
7th -- The New York Observer ( Andrew Sarris ) : The 10 Best English - Language Films of 2002 9th -- Time ( Richard Schickel ) : Top 10 Movies of 2002 10th --
Rolling Stone ( Peter Travers ) : The Best Movies of 2002 N / A -- The Daily Californian : Best Films of 2002 Awards and honors ( edit ) In 2003 , Eminem won
the Academy Award for Best Original Song at the 75th Academy Awards , for his single `` Lose Yourself '' from the soundtrack of 8 Mile . Thus he became the
first hip hop artist ever to win an Academy Award . He was not present at the ceremony , but musician Luis Resto accepted the award .
</item 13>

<item 14>
8 Mile (film)
He was not present at the ceremony , but musician Luis Resto accepted the award . The film has been nominated for 32 awards , winning 11 . ( show ) List of
awards and nominations Year Award Result Recipient 2003 Academy Award Best Original Song -- Lose Yourself Won Eminem , Luis Resto and Jeff Bass Black Reel
Awards Best Original Soundtrack Nominated 8 Mile BMI Film Award for Music Won Eminem Most Performed Song from a Film -- Lose Yourself Won Eminem Broadcast Film
Critics Association Awards Critics Choice Award for Best Song -- Lose Yourself Won Eminem CNOMA Awards Best Make - Up Artist for a Feature Film Nominated Donald
Mowat Chicago Film Critics Association Awards Most Promising Performer Nominated Eminem European Film Awards Screen International Award Nominated Curtis Hanson
Golden Globe Award Best Original Song -- Lose Yourself Nominated Eminem Golden Trailer Awards Best Music Nominated 8 Mile Best of Show Nominated 8 Mile Most
Original Nominated 8 Mile Golden Reel Award Best Sound Editing in a Feature - Music - Musical Nominated Carlton Kaller Hollywood Makeup Artist and Hair Stylist
Guild Awards Best Contemporary Makeup - Feature Nominated Donald Mowat , Ronnie Specter ,
</item 14>

<item 15>
8 Mile (film)
He said that Eminem , as an actor , is `` convincing without being too electric '' and `` survives the X-ray truth - telling of the movie camera '' In the At
the Movies with Ebert and Roeper review , both Ebert and Richard Roeper gave the film a thumbs up ; Roeper said that Eminem has a `` winning screen presence ''
and `` raw magic '' to him . He was happy with Rabbit 's `` tender side '' presented through his relationship with the `` adorable '' Greenfield as his sister ,
but felt that Basinger was `` really miscast '' . Roeper said : `` 8 Mile probably wo n't win converts to rap , but it should thrill Eminem fans . '' Peter
Travers gave the film 3.5 out of 4 stars . He said that 8 Mile `` is a real movie , not a fast - buck package to exploit the fan base of a rap nonentity '' that
`` qualifies as a cinematic event by tapping into the roots of Eminem and the fury and feeling that inform his rap . ''
</item 15>

<item 16>
*8 Mile* is a 2002 hip-hop drama directed by Curtis Hanson and starring Eminem as Jimmy “B-Rabbit” Smith, a poor Detroit factory worker striving to become a
rapper in a predominantly Black music scene. Loosely inspired by Eminem’s upbringing, the film is set near Detroit’s 8 Mile Road, which divides the city from
its suburbs. A critical and commercial success, it grossed $242.9 million worldwide; Eminem won an Academy Award for “
</item 16>

<item 17>
8 Mile (film)
Chicago Sun - Times . Retrieved 2011 - 02 - 27 . Jump up ^ http://apps.tvplex.go.com/ebertandthemovies/audioplayer.cgi?file=021111_8_mile Jump up ^ `` 8 Mile ''
. Rolling Stone . Retrieved 15 September 2016 . Jump up ^ Ramirez , Erika ( November 8 , 2012 ) . `` Top 10 Best Hip - Hop Movies Ever '' . Billboard .
Prometheus Global Media . Retrieved February 17 , 2014 . Jump up ^ Sarris , Andrew ( January 13 , 2003 ) . `` The Best Films of 2002 , And a Few Honorable
Mentions '' . The New York Observer . The New York Observer , LLC . Retrieved February 17 , 2014 . Jump up ^ Schickel , Richard ( December 12 , 2002 ) . `` Top
10 Everything 2002 : Movies ( Schickel ) '' . Time . Time Inc . Retrieved February 17 , 2014 .
</item 17>

<item 18>
8 Mile (film)
The site 's consensus is that `` Even though the story is overly familiar , there 's enough here for an engaging ride . '' On Metacritic , which assigns a
weighted mean rating out of 100 reviews from film critics , the film has rating score of 77 based on 38 reviews , which indicates `` generally favorable reviews
'' . CinemaScore polls conducted during the opening weekend revealed the average grade cinemagoers gave 8 Mile was B+ on an A+ to F scale , with the core under
- 21 demographics giving it an A . Roger Ebert gave the film 3 out of 4 stars . He said that we `` are hardly started in 8 Mile , and already we see that this
movie stands aside from routine debut films by pop stars '' and that it is `` a faithful reflection of his myth '' .
</item 18>

<item 19>
8 Mile (film)
Jimmy works at a car factory . When he asks for extra shifts , his supervisor laughs and dismisses his request on account of his habitual lateness . Jimmy
befriends a woman named Alex . Over time , Jimmy begins to take more responsibility for the direction of his life . When he exhibits an improved attitude and
performance at work , his supervisor grants him the extra shifts he requested . Stephanie receives a notice evicting her and the family as she can not pay rent
. Despite Stephanie 's best attempts to keep the eviction notice a secret , Greg finds out about it . A fight ensues between him and Jimmy , and Greg leaves
Stephanie for good . Jimmy 's friendship with Wink , a radio DJ with ties to a record label promoter , becomes strained after he discovers that Wink does
promotional work for Jimmy 's rivals , a rap group known as the `` Leaders of the Free World . '' At one point , Jimmy and his friends get into a violent brawl
with the Leaders , which is disrupted when Jimmy 's friend Cheddar Bob pulls out a gun and accidentally shoots himself in the leg ; he survives but is confined
to crutches .
</item 19>

<item 20>
8 Mile (film)
The title is derived from 8 Mile Road , the highway between the predominantly black city of Detroit and Wayne County and the predominantly White Oakland County
and Macomb County suburbs . It was filmed mostly on location . 8 Mile was a critical and commercial success . Eminem won the Academy Award for Best Original
Song for `` Lose Yourself . '' Contents ( hide ) 1 Plot 2 Cast 3 Music 4 Reception 4.1 Box office 4.2 Critical reception 4.3 Top lists 4.4 Awards and honors 5
References 6 External links Plot ( edit ) In 1995 in Detroit , Jimmy `` B - Rabbit '' Smith Jr. is a blue - collar worker from a poor family . He has moved back
north of 8 Mile Road to the run - down trailer home in Warren , Michigan of his alcoholic mother Stephanie , his little sister Lily , and Stephanie 's abusive
live - in boyfriend Greg . Although encouraged by his friends , Jimmy worries about his potential as a rapper . He falters during a rap battle one night at a
local venue , the Shelter , and he leaves the stage humiliated . Jimmy works at a car factory .
</item 20>
=== END ITEM id=949d7d8e2eb61c23 ===
