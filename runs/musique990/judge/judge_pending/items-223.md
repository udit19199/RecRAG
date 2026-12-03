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

=== ITEM id=c52cc74351310078 ===
Gold sentences and facts:
Sentence 0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode 'Care and Protection', which was also the first in the series.
  Fact 0.0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield.
  Fact 0.1: R. D. Wingfield created the character Detective Inspector Jack Frost.
  Fact 0.2: Jack Frost is more famously known in the television series 'A Touch of Frost'.
  Fact 0.3: In the television series 'A Touch of Frost', the character Jack Frost is played by Sir David Jason.
  Fact 0.4: The Frost at Christmas novel was adapted into the TV episode 'Care and Protection'.
  Fact 0.5: 'Care and Protection' was the first episode in the series.
Sentence 1: The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997 Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz, who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
  Fact 1.0: The film stars Tim Allen returning as Scott Calvin / Santa Claus.
  Fact 1.1: The film stars Martin Short as Jack Frost.
  Fact 1.2: Allen and Short had previously worked together in the 1997 Disney comedy feature film Jungle 2 Jungle.
  Fact 1.3: Most of the supporting actors from the first two films reprise their roles.
  Fact 1.4: David Krumholtz is the exception to the supporting actors reprising their roles.
  Fact 1.5: David Krumholtz played Bernard the Arch-elf and is absent from this film.
  Fact 1.6: Curtis, played by Spencer Breslin, was previously the Assistant Head Elf.
  Fact 1.7: Curtis has been promoted to Bernard's former position.
  Fact 1.8: Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary.
  Fact 1.9: This was Peter Boyle's final film to be released before he died from cancer one month after its release.
  Fact 1.10: The 2008 film All Roads Lead Home would be released posthumously.

Retrieved items:
<item 1>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
</item 1>

<item 2>
Rise of the Guardians
Set about 300 years after the book series, the film tells a story about Guardians Santa Claus, the Tooth Fairy, the Easter Bunny, and the Sandman, who enlist
Jack Frost to stop Pitch Black from engulfing the world in darkness. The film was nominated for the Golden Globe Award for Best Animated Feature Film. This was
the last DreamWorks Animation film to be distributed by Paramount Pictures.
</item 2>

<item 3>
The Santa Clause 2
Released on November 1, 2002, the film received mixed reviews from critics and grossed $172 million worldwide on a $65 million budget. It was followed by
another sequel, The Santa Clause 3: The Escape Clause, released in 2006.
</item 3>

<item 4>
Santa Baby
"Santa Baby" is a 1953 Christmas song written by Joan Javits (the niece of Senator Jacob K. Javits) and Philip Springer, sung originally by Eartha Kitt. The
song is a tongue-in-cheek look at a Christmas list addressed to Santa Claus by a woman who wants extravagant gifts such as sables, yachts, and decorations from
Tiffany's.
</item 4>

<item 5>
Father Brown (2013 TV series)
The series is set during the early 1950s, in the fictional Cotswold village of Kembleford, where Father Brown, priest at St Mary's Catholic Church, solves
murder cases. A bumbling police inspector, who often arrests the wrong suspect, gets annoyed by Father Brown's success.
</item 5>

<item 6>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 6>

<item 7>
Frost at Christmas
Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is
more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode
'Care and Protection', which was also the first in the series.
</item 7>

<item 8>
NORAD Tracks Santa
NORAD Tracks Santa is an annual Christmas - themed entertainment program, which has existed since 1955, produced under the auspices of the North American
Aerospace Defense Command (NORAD). Every year on Christmas Eve, NORAD purports to track Santa Claus as he leaves the North Pole and delivers presents to
children around the world.
</item 8>

<item 9>
Santa Fe Scouts
Santa Fe Scouts is a 1943 American Western "Three Mesquiteers" B-movie directed by Howard Bretherton and starring Bob Steele, Tom Tyler and Jimmie Dodd.
</item 9>

<item 10>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 10>

<item 11>
Secret of the Wings
Mae Whitman as Tinker Bell, a tinker fairy and Periwinkle's twin sister. Lucy Hale as Periwinkle, a frost fairy and Tinker Bell's twin sister. Timothy Dalton as
Lord Milori, the lord of the Winter Woods and Queen Clarion's love interest. Jeff Bennett as Dewey, a frost fairy. Lucy Liu as Silvermist, a water fairy. Raven
- Symone as Iridessa, a light fairy. Megan Hilty as Rosetta, a garden fairy. Pamela Adlon as Vidia, a fast - flying fairy. Angela Bartys as Fawn, an animal
fairy. Matt Lanter as Sled, a frost fairy and Rosetta's love interest. Debby Ryan as Spike, a frost fairy and Periwinkle's best friend. Grey DeLisle as Gliss, a
frost fairy and Periwinkle's secondary best friend. Rob Paulsen as Bobble, a wispy tinker fairy with large glasses and Clank's best friend. Jeff Bennett as
Clank, a large tinker fairy.
</item 11>

<item 12>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 12>

<item 13>
The Cleveland Show
Reagan Gomez - Preston plays Roberta Tubbs, the stepdaughter of Cleveland. Gomez has stated that she uses her own voice to portray Roberta, and that she herself
gets mistaken for a fifteen - year - old over the phone ``all the time. ''Before Gomez was cast as Roberta, Nia Long (who co-starred with Lathan in The Best Man
franchise) provided the character's voice during the first thirteen episodes. According to Long, she was replaced because producers decided they wanted an
actress with a younger - sounding voice, given that the character is a teenager.
</item 13>

<item 14>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 14>

<item 15>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 15>

<item 16>
The Family Stone
The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight
girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her
sister to join her for emotional support, triggering further complications.
</item 16>

<item 17>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 17>

<item 18>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 18>

<item 19>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 19>

<item 20>
Shrek the Third
The story takes place eight months after the marriage of Shrek and Fiona in the first film. Reluctantly reigning over the kingdom of Far, Far Away, Shrek sets
out to find the next heir to the throne -- Fiona's cousin Artie, while Prince Charming is plotting to overthrow Shrek and become king.
</item 20>

<item 21>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 21>

<item 22>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 22>

<item 23>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 23>

<item 24>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 24>

<item 25>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 25>

<item 26>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 26>

<item 27>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
</item 27>

<item 28>
A Very Brady Christmas
A Very Brady Christmas is a 1988 American made - for - television comedy - drama film starring the original cast members of the 1969 -- 1974 sitcom The Brady
Bunch, with the exception of Susan Olsen, who was on her honeymoon at the time of filming and was replaced by Jennifer Runyon in the role of Cindy. Ron Kuhlman
and Jerry Houser both reprised their characters from the short - lived 1981 sitcom The Brady Brides.
</item 28>

<item 29>
List of Ghost Whisperer characters
Jim Clancy, played by David Conrad is Melinda's (Jennifer Love Hewitt) husband. He is the only cast member other than Hewitt to appear in every episode.
</item 29>

<item 30>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 30>

<item 31>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 31>

<item 32>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 32>

<item 33>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 33>

<item 34>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 34>

<item 35>
Shrek the Third
Shrek the Third is a 2007 American computer - animated fantasy comedy film and the third installment in the Shrek franchise, produced by DreamWorks Animation.
It is the sequel to 2004's Shrek 2, and is the first in the series to be distributed by Paramount Pictures, which acquired DreamWorks Pictures, the former
parent of DreamWorks Animation, in 2006. Chris Miller and Raman Hui directed and co-directed the film, respectively, with the former also co-writing the
screenplay with Jeffrey Price, Peter S. Seaman, and Aron Warner. In addition to Mike Myers, Eddie Murphy, Cameron Diaz, Antonio Banderas, Rupert Everett, Julie
Andrews, and John Cleese, who reprise their roles from Shrek 2, the film also features Justin Timberlake in the role of Arthur Pendragon and Eric Idle as
Merlin. Harry Gregson - Williams composed the original music for the film. The story takes place eight months after the marriage of Shrek and Fiona in the first
film.
</item 35>

<item 36>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 36>

<item 37>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 37>

<item 38>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 38>

<item 39>
Miracle on 34th Street
Kris Kringle (Edmund Gwenn) is indignant to find that the man assigned to play Santa in the annual Macy's Thanksgiving Day Parade (Percy Helton) is intoxicated.
When he complains to event director Doris Walker (Maureen O'Hara), she persuades Kris to take his place. He does so well, he is hired to play Santa at Macy's
flagship New York City store on 34th Street.
</item 39>

<item 40>
Robert Englund
Robert Barton Englund (born June 6, 1947) is an American actor, voice actor, singer, and director, best known for playing the infamous serial killer Freddy
Krueger in the Nightmare on Elm Street film series. He received a Saturn Award nomination for Best Supporting Actor for A Nightmare on Elm Street 3: Dream
Warriors in 1987 and A Nightmare on Elm Street 4: The Dream Master in 1988. Englund is a classically trained actor.
</item 40>

<item 41>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R.D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 41>

<item 42>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 42>

<item 43>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 43>

<item 44>
Father of Four in the Snow
Father of Four in the Snow () is a 1954 Danish family film directed by Alice O'Fredericks and starring Ib Schønberg. It was produced under the ASA Film banner.
</item 44>

<item 45>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 45>

<item 46>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 46>

<item 47>
Casper (film)
Christina Ricci as Kathleen ``Kat ''Harvey, Dr. James Harvey's 13 - year - old daughter and Casper's love interest, who has lost her mother and wants to make a
friend.
</item 47>

<item 48>
Daddy's Home 2
Following the events of the first film, Brad and Dusty (Will Ferrell and Mark Wahlberg) must deal with their intrusive fathers, Don and Kurt (John Lithgow and
Mel Gibson) during the holidays, along with Dusty's conflict with his stepchild's biological father, Roger (John Cena).
</item 48>

<item 49>
Joshua Gomez
Joshua Eli Gomez (born November 20, 1975) is an American actor best known for his role as Morgan Grimes on "Chuck". He is the younger brother of actor Rick
Gomez. Gomez appeared in a recurring role in the CBS series "Without a Trace" as computer tech James Mackeroy. He appeared in a series of IBM commercials, a
series of Wendy's commercials (Ranch Tooth), and a commercial for Garmin. He also made a cameo on "Freddy's Nightmares". He played Sammy Stinger in "Bring It On
Again", 2004.
</item 49>

<item 50>
Back to the Future Part II
Back to the Future Part II is a 1989 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to
the 1985 film Back to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F.
Wilson, and Lea Thompson and continues immediately following the original film. After repairing the damage to history done by his previous time travel
adventures, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015 to prevent McFly's future son from ending up imprisoned. However,
their presence allows Biff Tannen (Wilson) to steal Doc's DeLorean time machine and travel to 1955, where he alters history by making his younger self wealthy.
</item 50>

<item 51>
Shrek the Halls
Shrek the Halls is an American Christmas computer-animated comedy television special that premiered on the American television network ABC on Wednesday,
November 28, 2007. The thirty minute Christmas special was directed by Gary Trousdale and produced by DreamWorks Animation. Mike Myers, Eddie Murphy, Cameron
Diaz and Antonio Banderas reprised their roles from the feature films. This Christmas special takes place between "Shrek the Third" and "Shrek Forever After".
This television special was based on the children's book "Shrek!" by the writer William Steig, was published on October 17, 1990.
</item 51>

<item 52>
A Touch of Frost
The series stars David Jason as Detective Inspector William Edward ``Jack ''Frost, an experienced and dedicated detective who frequently clashes with his
superiors. In his cases, Frost is usually assisted by a variety of different detective sergeants or constables, with each bringing a different slant to the
particular case. Comic relief is provided by Frost's interactions with the bureaucratically - minded Superintendent Norman`` Horn - rimmed Harry'' Mullett,
played by Bruce Alexander.
</item 52>

<item 53>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 53>

<item 54>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 54>

<item 55>
The Santa Clause
The Santa Clause is a 1994 American Christmas fantasy family comedy film directed by John Pasquin. The first film in the Santa Clause film series, it stars Tim
Allen as Scott Calvin, an ordinary man who accidentally causes Santa Claus to fall from his roof on Christmas Eve. When he and his young son, Charlie, finish
St. Nick's trip and deliveries, they go to the North Pole where Scott learns that he must become the new Santa and convince those he loves that he is indeed
Father Christmas.
</item 55>

<item 56>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 56>

<item 57>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R. D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 57>

<item 58>
The Lego Movie (franchise)
Film U.S. release date Director (s) Screenwriter (s) Story by Producer (s) The Lego Movie February 7, 2014 (2014 - 02 - 07) Phil Lord & Christopher Miller Dan
Hageman, Kevin Hageman, Phil Lord & Christopher Miller Dan Lin and Roy Lee The Lego Batman Movie February 10, 2017 (2017 - 02 - 10) Chris McKay Seth Grahame -
Smith, Chris McKenna, Erik Sommers, Jared Stern & John Whittington Seth Grahame - Smith Dan Lin, Phil Lord, Christopher Miller and Roy Lee The Lego Ninjago
Movie September 22, 2017 (2017 - 09 - 22) Charlie Bean, Paul Fisher & Bob Logan Bob Logan, Paul Fisher, William Wheeler, Tom Wheeler, Jared Stern & John
Whittington Hilary Winston, Bob Logan, Paul Fisher, William Wheeler, Tom Wheeler, Dan Hageman & Kevin Hageman Dan Lin, Phil Lord, Christopher Miller, Chris
McKay, Maryann Garger and Roy Lee The Lego Movie 2: The Second Part February 8,
</item 58>

<item 59>
Charlie's Angels
Actor Character Seasons Years 5 Kate Jackson Sabrina Duncan Main 1976 -- 1979 Farrah Fawcett Jill Munroe Main Guest 1976 -- 1977 Jaclyn Smith Kelly Garrett Main
1976 -- 1981 Cheryl Ladd Kris Munroe Main 1977 -- 1981 Shelley Hack Tiffany Welles Main 1979 -- 1980 Tanya Roberts Julie Rogers Main 1980 -- 1981 David Doyle
John Bosley Main 1976 -- 1981 John Forsythe (voice) Charles ``Charlie ''Townsend Main 1976 -- 1981
</item 59>

<item 60>
Back to the Future Part III
"Back to the Future Part III" was filmed in California and Arizona, and was produced on a $40 million budget back-to-back with "Part II". "Part III" was
released in the United States on May 25, 1990, six months after the previous installment. "Part III" earned $244.5 million worldwide, making it the
sixth-highest-grossing film of 1990.
</item 60>

<item 61>
Miracle on 34th Street
Miracle on 34th Street Theatrical release poster Directed by George Seaton Produced by William Perlberg Screenplay by George Seaton Story by Valentine Davies
Starring Maureen O'Hara John Payne Natalie Wood Edmund Gwenn Music by Cyril J. Mockridge Cinematography Lloyd Ahern Charles G. Clarke Edited by Robert L.
Simpson Production company 20th Century Fox Distributed by 20th Century Fox Release date June 4, 1947 (1947 - 06 - 04) Running time 96 minutes Country United
States Language English Budget $630,000 Box office $2.7 million (US rentals)
</item 61>

<item 62>
Chocolate with Nuts
``Chocolate with Nuts ''is the 12th episode in the third season, and the 52nd overall episode of American animated television series SpongeBob SquarePants. It
is written by the storyboard directors, Paul Tibbitt and Kaz, alongside Kent Osborne and Merriwether Williams, with Andrew Overtoom serving as animation
director. It was produced in 2001 and aired on Nickelodeon in the United States on June 1, 2002. In this episode, SpongeBob and Patrick become entrepreneurs in
an attempt to live the fancy life.
</item 62>

<item 63>
Anna (Frozen)
Princess Anna of Arendelle is a fictional character who appears in Walt Disney Animation Studios' 53rd animated film Frozen. She is voiced by Kristen Bell as an
adult. At the beginning of the film, Livvy Stubenrauch and Katie Lopez provided her speaking and singing voice as a young child, respectively. Agatha Lee Monn
portrayed her as a nine - year - old (singing).
</item 63>

<item 64>
Ernest Saves Christmas
Ernest Saves Christmas is a 1988 American Christmas comedy film directed by John R. Cherry III and starring Jim Varney. This is the first film to feature
Gailard Sartain's character, Chuck along with Bill Byrge as his brother, Bobby. They made their first appearance in the television series "Hey Vern, It's
Ernest!", which was in production at the same time as this film. "Ernest Saves Christmas" is the third film to feature Varney's character Ernest P. Worrell, and
chronicles Ernest's attempt to help find a replacement for an aging Santa Claus.
</item 64>

<item 65>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 65>

<item 66>
Miracle on 34th Street
Miracle on 34th Street (originally released in the United Kingdom as The Big Heart) is a 1947 American Christmas comedy - drama film written and directed by
George Seaton and based on a story by Valentine Davies. It stars Maureen O'Hara, John Payne, Natalie Wood and Edmund Gwenn. The story takes place between
Thanksgiving Day and Christmas Day in New York City, and focuses on the impact of a department store Santa Claus who claims to be the real Santa. The film has
become a perennial Christmas favorite.
</item 66>

<item 67>
The Lord of the Rings (film series)
Tolkien Starring Elijah Wood Ian McKellen Liv Tyler Viggo Mortensen Sean Astin Cate Blanchett John Rhys - Davies Bernard Hill Billy Boyd Dominic Monaghan
Orlando Bloom Christopher Lee Hugo Weaving Miranda Otto David Wenham Brad Dourif Karl Urban John Noble Sean Bean Ian Holm Andy Serkis (See below) Music by
Howard Shore Cinematography Andrew Lesnie Edited by John Gilbert (The Fellowship of the Ring) Michael J. Horton Jabez Olssen (The Two Towers) Jamie Selkirk (The
Return of the King) Production company WingNut Films The Saul Zaentz Company Distributed by New Line Cinema Release date 19 December 2001 (2001 - 12 - 19) (The
Fellowship of the Ring) 18 December 2002 (2002 - 12 - 18) (The Two Towers) 17 December 2003 (2003 - 12 - 17) (The Return of the King) Running time 558 minutes
(theatrical edition length) Country New Zealand United States Language English Budget $281,000,000 Box office $2,917,506,956
</item 67>

<item 68>
Freaky Friday (2003 film)
Anna Coleman is an average teenager with a stressful life due to her stodgy widowed mother, Tess, and annoying younger brother, Harry. The conflicts revolve
around: Tess's upcoming second marriage to Ryan, which Anna is not emotionally ready for due to her father's death three years before; Anna's pop rock band -
Pink Slip - which Tess hates because according to Anna, she thinks that they are all noise; Anna's claims about her archrival, Stacey Hinkhouse, who does n't
stop tormenting her and has Tess convinced that she and Anna are still best friends like they used to be; and her sadistic English teacher, Mr. Elton Bates, who
gives her an ``F ''on everything she does no matter how hard she tries. Tess also disapproves of Anna's crush, Jake, an older student. To make matters worse,
Anna gets detention twice during the school day. One for backtalking to Mr. Bates in the hallway, and another for hitting Stacey in the back with a volleyball
on purpose during physical education after Stacey did it multiple times to her on purpose and got away scot free.
</item 68>

<item 69>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 69>

<item 70>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 70>

<item 71>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 71>

<item 72>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 72>

<item 73>
Small Soldiers
Small Soldiers is a 1998 American science fiction war film, directed by Joe Dante and starring Kirsten Dunst and Gregory Smith, and the voices of Frank Langella
and Tommy Lee Jones. It revolves around a conflict between two factions of sentient action figures, the Gorgonites and the Commando Elite. When an adolescent
brings the Gorgonites to his home, he and those around him become targeted by the Commando Elite, who are programmed to eliminate the Gorgonites and their
allies. Frank Langella and Tommy Lee Jones who co-star, are the voices of the leaders of the Gorgonites and the Commando Elite, respectively.
</item 73>

<item 74>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 74>

<item 75>
John Kassir
He is also known for his various roles in season 1 of The Amanda Show. He voiced the Ice King in the original Adventure Time pilot but was replaced by Tom Kenny
for the series. He also provided additional voice over work for Sonic the Hedgehog, Eek! The Cat, The Brothers Flub, Dead Rising, Casper's Scare School, Spider
- Man 3, Curious George 2: Follow That Monkey!, Diablo III, Monsters University, The Prophet, Halo 5: Guardians and The Secret Life of Pets.
</item 75>

<item 76>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer. He is best known for his work scoring many episodes of "The Simpsons", of
which he had been the sole composer between 1990 and 2017. Clausen has scored or orchestrated music for more than 30 films and television shows, including
"Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off". Clausen received an Honorary Doctorate of Music from the prestigious Berklee College of
Music in 1996.
</item 76>

<item 77>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 77>

<item 78>
The Cleveland Show
Jason Sudeikis plays Holt Richter, one of Cleveland's drinking buddies with a short stature, and Terry Kimple, one of Cleveland's longtime friends who now works
with him at Waterman Cable. Sudeikis originally began as a recurring cast member, but starting with the episode ``Harder, Better, Faster, Browner '', he was
promoted to a series regular.
</item 78>

<item 79>
Miracle on 34th Street
Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe
in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa,
but he insists that he is.
</item 79>

<item 80>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 80>

<item 81>
Miss Spider's Sunny Patch Kids
Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana that premiered on Treehouse TV and Nick Jr. on
March 31, 2003. It was based on David Kirk's book series of the same name and serves as the pilot to the show "Miss Spider's Sunny Patch Friends". Voices
included Brooke Shields, Rick Moranis and Tony Jay. The characters are CGI animated insects and arachnids in a relatively natural setting, but with
anthropomorphic qualities appropriate for a children's story.
</item 81>

<item 82>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 82>

<item 83>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 83>

<item 84>
Cheaper by the Dozen (2003 film)
Tom's a coach at a college in Indiana, where he had 12 kids. Kate wrote a book to send to her friend to publish it. Tom receives an offer from his friend to
coach at his alma mater in Evanston, IL. Tom accepts the offer, and he and Kate make plans to move to Evanston. So the entire Baker family move there. The
setting at the Bakers' new home is tense. The situation at school is bad. When her book is ready for publication, Kate soon goes on a book tour to promote it.
Tom hires Nora & Hank to manage the little kids. When Nora & Hank arrive, the little kids plan to prank Hank, which they do. The prank makes Nora & Hank refuse
to babysit. Tom berates the young kids for their prank. Kate leaves for her book tour & Tom realizes he ca n't handle the kids on his own. He brings the
football players from work to the family's house for practicing in the living room to prepare for the big game as the children perform chores & their playtime.
But the kids cause trouble at school.
</item 84>

<item 85>
Santa Claus Is Comin' to Town (film)
Santa Claus Is Comin 'to Town is a 1970 Christmas stop motion animated television special produced by Rankin / Bass Productions. The film stars Fred Astaire as
the narrator S.D. Kluger, Mickey Rooney as Kris Kringle / Santa Claus, Keenan Wynn as the Winter Warlock, and Paul Frees in various roles. The film tells the
story of how Santa Claus and several Claus - related Christmas traditions came to be. It is based on the hit Christmas song Santa Claus Is Comin' to Town, which
was introduced on radio by Eddie Cantor in 1934, and the story of Saint Nicholas.
</item 85>

<item 86>
Cheaper by the Dozen (2003 film)
But the kids cause trouble at school. Kate hears from the kids about the chaos and comes home to deal with it. Diane decides to create another promotion by
inviting Oprah to tape a segment about the Bakers in their home. Despite coaching from Kate, the Bakers do n't show the family Kate described in her book. With
Mark all agitated due to his frog's death, an altercation occurs before the segment starts, causing it's cancellation. Mark flees from home. Tom finds Mark on a
train. The Baker family reunites, address their issues with each other, & Tom quits his job.
</item 86>

<item 87>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 87>

<item 88>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 88>

<item 89>
Grown Ups (film)
In 1978, five childhood friends win their junior high school basketball championship. Afterwards, they celebrate at a rented lake house. The friends' coach,
whom they nickname ``Buzzer ''(Blake Clark), encourages them to live their lives in a similar way to how they played the game. Thirty years later, Lenny (Adam
Sandler) has become an ambitious Hollywood talent agent with his wife, fashion designer Roxanne (Salma Hayek), and his three children -- daughter Becky (Alexys
Nicole Sanchez) and two sons Greg (Jake Goldberg) and Keith (Cameron Boyce). The boys act very spoiled in his vicinity, much to his annoyance. Eric (Kevin
James) claims he is now a co-owner of a lawn furniture company, but is disappointed in his wife Sally (Maria Bello) for continuing to breastfeed Bean (Morgan
Gingerich), one of his two children, the other being Donna (Ada - Nicole Sanger). Kurt (Chris Rock) is a stay - at - home father with two children, Andre and
Charlotte (Nadji Jeter and China Anne McClain).
</item 89>

<item 90>
The Night Before Christmas (1933 film)
The Night Before Christmas, also known as Santa's Toys, is a 1933 American Pre-Code animated short film produced by Walt Disney Productions and released by
United Artists. Part of the "Silly Symphony" series, the film is an adaptation of Clement Clarke Moore's poem "A Visit from St. Nicholas", popularly called "The
Night Before Christmas". The film was directed by Disney animator Wilfred Jackson.
</item 90>

<item 91>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 91>

<item 92>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 92>

<item 93>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 93>

<item 94>
Father Brown (2013 TV series)
Father Brown Genre Detective Based on Father Brown short stories by G.K. Chesterton Developed by Rachel Flowerday Tahsin Guner Starring Mark Williams Sorcha
Cusack Hugo Speer Tom Chambers Nancy Carroll Alex Price Jack Deam John Burton Emer Kenny Theme music composer Debbie Wiseman Opening theme 'Father Brown Theme'
Country of origin United Kingdom Original language (s) English No. of series 6 (seventh commissioned) No. of episodes 70 (list of episodes) Production Executive
producer (s) Will Trotter John Yorke Producer (s) Ceri Meyrick Caroline Slater Cinematography Stuart Biddlecombe Running time 45 -- 50 minutes Production
company (s) BBC Productions Release Original network BBC One (2013 -- present) BBC One HD (2013 -- present) Picture format HDTV 1080i Audio format Stereo
Original release 14 January 2013 (2013 - 01 - 14) -- present External links Website
</item 94>

<item 95>
Snow White and the Huntsman
Kristen Stewart as Snow White Raffey Cassidy as young Snow White Chris Hemsworth as Eric the Huntsman Charlize Theron as Queen Ravenna, Snow White's evil
stepmother Izzy Meikle - Small as young Ravenna Sam Claflin as William, son of Duke Hammond Xavier Atkins as young William Sam Spruell as Finn, Ravenna's
brother and enforcer Elliot Reeve as young Finn Vincent Regan as Duke Hammond, William's father Lily Cole as Greta, a young girl who befriends Snow White Noah
Huntley as King Magnus, Snow White's father Liberty Ross as Queen Eleanor, Snow White's mother Chris Obi as the voice of Mirror Man, the physical form of the
Magic Mirror Rachael Stirling as Anna Hattie Gotobed as Lily Greg Hicks as Black Knight General Peter Ferdinando as Black Knight Anastasia Hille as Ravenna's
Mother
</item 95>

<item 96>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 96>

<item 97>
You're a Mean One, Mr. Grinch
Jim Carrey sang this song in the 2000 live action film adaptation, Dr. Seuss' How the Grinch Stole Christmas, as the Grinch himself.
</item 97>

<item 98>
Sabrina the Teenage Witch (disambiguation)
When the series finished its fourth season, several secondary characters left the show, including Martin Mull and Nate Richert. Richert, who played Sabrina's
boyfriend Harvey since the first season, was cut in order to give the show a more ``grown - up look ''as Sabrina was about to attend college. The decision was
later rescinded, and Richert appeared in three episodes of season five and then returned as a series regular in season six and seven.
</item 98>

<item 99>
The Spirit of Christmas (short film)
Spirit of Christmas is the name of two different animated short films made by Trey Parker and Matt Stone. They are precursors to the animated series "South
Park". To differentiate the two, they are often referred to as Jesus vs. Frosty (1992) and Jesus vs. Santa (1995).
</item 99>

<item 100>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 100>
=== END ITEM id=c52cc74351310078 ===
