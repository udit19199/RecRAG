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

=== ITEM id=854ebdbcba0c9382 ===
Gold sentences and facts:
Sentence 0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
  Fact 0.0: In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name.
  Fact 0.1: Time commented with approval on Sacha Baron Cohen's singing ability.
  Fact 0.2: Time commented with approval on Sacha Baron Cohen's visual similarity to Mercury.
  Fact 0.3: In July 2013, Sacha Baron Cohen dropped out of the role due to 'creative differences' between him and the surviving band members.
  Fact 0.4: In December 2013, it was announced that Ben Whishaw had been chosen to replace Cohen in the role of Mercury.
  Fact 0.5: Ben Whishaw was best known for playing Q in the James Bond film Skyfall.
  Fact 0.6: The film is being written by Peter Morgan.
  Fact 0.7: Peter Morgan had been nominated for Oscars for his screenplays The Queen and Frost/Nixon.
  Fact 0.8: The film is being co-produced by Robert De Niro's TriBeCa Productions.
  Fact 0.9: The film will focus on Queen's formative years and the period leading up to the celebrated performance at the 1985 Live Aid concert.
Sentence 1: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas: one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise in New York City.
  Fact 1.0: The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola.
  Fact 1.1: The Godfather Part II was written from a screenplay co-written by Francis Ford Coppola and Mario Puzo.
  Fact 1.2: The Godfather Part II stars Al Pacino and Robert De Niro.
  Fact 1.3: The Godfather Part II is partially based on Puzo's 1969 novel The Godfather.
  Fact 1.4: The Godfather Part II is both a sequel and a prequel to The Godfather.
  Fact 1.5: One storyline of The Godfather Part II picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family.
  Fact 1.6: Michael Corleone is protecting the family business in the aftermath of an attempt on his life.
  Fact 1.7: The prequel storyline covers the journey of Michael Corleone's father, Vito Corleone (De Niro).
  Fact 1.8: The prequel storyline covers Vito Corleone's journey from his Sicilian childhood to the founding of his family enterprise in New York City.

Retrieved items:
<item 1>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 1>

<item 2>
Thane to the Throne
Thane to the Throne is the fifth studio album released by American power metal band Jag Panzer, released in 2000. It is a concept album based on William
Shakespeare's Macbeth.
</item 2>

<item 3>
UHF (film)
Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of
George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company
for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming
took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
</item 3>

<item 4>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 4>

<item 5>
Malta Story
Malta Story is a 1953 British war film, directed by Brian Desmond Hurst, which is based on the heroic air defence of Malta during the Siege of Malta in the
Second World War. The film uses real and unique footage of the locations at which the battles were fought and includes a love story between a RAF pilot and a
Maltese woman, as well as the anticipated execution of her brother, caught as an Italian spy. The character of "Peter Ross" is loosely based on Adrian
Warburton.
</item 5>

<item 6>
Proud Mary (film)
Mary is a successful hitwoman working for an organized crime family in Boston. However, her life is completely shifted when she meets a young boy whose path she
crosses when a professional hit goes wrong and she leaves the boy orphaned.
</item 6>

<item 7>
Al Viola
Alfred Viola (June 16, 1919 – February 21, 2007) was an American jazz guitarist who worked with Frank Sinatra for 25 years and also played the mandolin on the
soundtrack of the film "The Godfather."
</item 7>

<item 8>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 8>

<item 9>
The Godfather Part II
The Godfather Part II is a 1974 American crime film produced and directed by Francis Ford Coppola from a screenplay co-written with Mario Puzo, starring Al
Pacino and Robert De Niro. Partially based on Puzo's 1969 novel The Godfather, the film is both sequel and prequel to The Godfather, presenting parallel dramas:
one picks up the 1958 story of Michael Corleone (Pacino), the new Don of the Corleone crime family, protecting the family business in the aftermath of an
attempt on his life; the prequel covers the journey of his father, Vito Corleone (De Niro), from his Sicilian childhood to the founding of his family enterprise
in New York City.
</item 9>

<item 10>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 10>

<item 11>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 11>

<item 12>
Robert Englund
Robert Barton Englund (born June 6, 1947) is an American actor, voice actor, singer, and director, best known for playing the infamous serial killer Freddy
Krueger in the Nightmare on Elm Street film series. He received a Saturn Award nomination for Best Supporting Actor for A Nightmare on Elm Street 3: Dream
Warriors in 1987 and A Nightmare on Elm Street 4: The Dream Master in 1988. Englund is a classically trained actor.
</item 12>

<item 13>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 13>

<item 14>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 14>

<item 15>
Rio (song)
Director Russell Mulcahy filmed the vivid music video for ``Rio '', which featured iconic images of the band in Antony Price suits, singing and playing around
on a yacht speeding over the crystal blue Caribbean Sea. Short segments show band members trying to live out their assorted daydreams, only to be teased,
tormented, and made fools of by a body - painted vixen Reema Ruspoli.
</item 15>

<item 16>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 16>

<item 17>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and, along with four other contest winners, is led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 17>

<item 18>
French Connection II
French Connection II is a 1975 action thriller film starring Gene Hackman and directed by John Frankenheimer. It is a fictional sequel to the initially true
story of the 1971 Academy Award winning picture "The French Connection". The film expands on the central character of Det. Jimmy "Popeye" Doyle who travels to
Marseille, France where he is attempting to track down French drug-dealer Alain Charnier, who escaped at the end of the first film. Hackman won an Academy Award
for Best Actor for the original "The French Connection" and he and Fernando Rey are the only returning cast members.
</item 18>

<item 19>
I Was Born to Love You (song)
``I Was Born to Love You ''Single by Freddie Mercury from the album Mr. Bad Guy B - side`` Stop All the Fighting'' Released 8 April 1985 Format 7 ''single
Recorded 1984 Musicland Studios, Munich Genre Pop rock, disco Length 3: 37 (7'' and album version) 7: 03 (12 ''extended version) Label CBS Songwriter (s)
Freddie Mercury Producer (s) Freddie Mercury and Reinhold Mack Freddie Mercury singles chronology ``Love Kills'' (1984)`` I Was Born to Love You ''(1985) ``Made
in Heaven'' (1985)`` Love Kills ''(1984) ``I Was Born to Love You'' (1985)`` Made in Heaven ''(1985)
</item 19>

<item 20>
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 20>

<item 21>
Titof
Titof was invited onto the set of a film by his friend Sebastian Barrio, a famous French porn actor. When the actor in a scene failed to perform, Titof was
asked to take over. Titof plays in both straight and gay productions. In addition to pornographic films for heterosexual audiences, he has produced and directed
two gay pornographic movies entitled "Titouch" and "Titouch 2", where he performed as both a top and as a bottom. He also performed in four other gay movies for
Hervé Bodilis: "Christophe", "Titof, pompier en service" (Titof, fireman on duty), "Permission à Paris" (On leave in Paris), and "Titof and the College Boys".
</item 21>

<item 22>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 22>

<item 23>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 23>

<item 24>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 24>

<item 25>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 25>

<item 26>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 26>

<item 27>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and is along with four other contest winners, subsequently led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 27>

<item 28>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 28>

<item 29>
Fred Gwynne
Fred Gwynne's performance as Jud Crandall in Pet Sematary was based on author Stephen King himself, who is only an inch shorter than the actor, and uses a
similarly thick Maine dialect. Gwynne also had roles in the movies Simon, On the Waterfront, So Fine, Disorganized Crime, The Cotton Club, Captains Courageous,
The Secret of My Success, Water, Ironweed, Fatal Attraction and The Boy Who Could Fly. Despite his misgiving about having been typecast, he also agreed to
reprise the role of Herman Munster for the 1981 TV reunion movie The Munsters' Revenge. Gwynne played Judge Chamberlain Haller in his last film, the 1992 comedy
My Cousin Vinny. As a Yale Law School - educated judge in the film, he used a Southern accent in his verbal sparring with Joe Pesci's character, Vincent ``Vinny
''Gambini.
</item 29>

<item 30>
Marvin Felix Camillo
Marvin Felix Camillo (born 1937, Newark, New Jersey – January 22, 1988, La Rochelle, France) was an American theater director and actor, noted for his founding
of The Family theater company, a group in New York largely made up of ex-convicts.
</item 30>

<item 31>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 31>

<item 32>
Roy Kinnear
Roy Mitchell Kinnear (8 January 1934 -- 20 September 1988) was an English actor. He is known for his roles in films directed by Richard Lester; including
Algernon in Help! (1965); Clapper in How I Won the War (1967); and Planchet in The Three Musketeers (1973), reprising the latter role in the 1974 and 1989
sequels. He is also known for playing Henry Salt in the 1971 film Willy Wonka & the Chocolate Factory.
</item 32>

<item 33>
Deafula
Deafula is a 1975 horror movie done completely in American Sign Language. A voice over is provided for those who do not understand sign language. The movie
starred Peter Wechsberg, who also serves as director and writer, under the pseudonym Peter Wolf.
</item 33>

<item 34>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 34>

<item 35>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 35>

<item 36>
Jason Morgan (General Hospital)
Jason Morgan is a fictional character on the ABC soap opera, General Hospital. Created by Thom Racina and Leah Laiman, he is most notably played by Daytime Emmy
Award - winning actor Steve Burton, who joined the cast in 1991 and vacated the role in 2012. Jason was born offscreen in September 1981 and the character made
his onscreen debut in November 1981 as the son of Dr. Alan Quartermaine (Stuart Damon) and his mistress, Susan Moore (Gail Ramsey), later adopted by Alan's wife
Dr. Monica Quartermaine (Leslie Charleson). As one of the longest - running characters on the show, the role was played by various child actors from 1982 to
1986. In 2014, actor Billy Miller was cast in the role.
</item 36>

<item 37>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 37>

<item 38>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 38>

<item 39>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 39>

<item 40>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 40>

<item 41>
The Omen
Released theatrically by 20th Century Fox in June 1976, "The Omen" received acclaim from critics and was a commercial success, grossing over $60 million at the
box office and becoming one of the highest-grossing films of 1976. The film earned two Oscar nominations, and won for Best Original Score for Jerry Goldsmith,
his only Oscar win. A scene from the film appeared at #16 on Bravo's The 100 Scariest Movie Moments. The film spawned a franchise, starting with "", released
two years later, and followed by a third installment, "", in 1981. A remake was released in 2006.
</item 41>

<item 42>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 42>

<item 43>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 43>

<item 44>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 44>

<item 45>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 45>

<item 46>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
</item 46>

<item 47>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 47>

<item 48>
Dominic Toretto
In The Fate of the Furious, Dom has betrayed his family and friends at the behest of a mysterious, seductive woman known as Cipher. After betraying his team to
steal an EMP device they were assigned to recover, it is revealed that Cipher -- the true mastermind behind both the attempted creation of the Nightshade device
in Fast & Furious 6 and also the near - theft of the God's Eye hacking device in Furious 7 -- has captured Elena and Dom's previously - unknown son, using them
as blackmail tools to ensure Dom's cooperation. Despite Cipher's dismissal of Dom's views on family and her access to multiple surveillance systems, Dom manages
to use his contacts to pass on a message to Magdalene Shaw, the mother of Deckard and Owen Shaw, allowing her to retrieve her sons and send them aboard Cipher's
plane via a tracking device slipped into Dom's necklace. Once the Shaws retrieve his son -- as Elena having been killed earlier for Cipher to make a point to
Dom -- Dom rejoins his team and destroys a Russian nuclear submarine Cipher was attempting to steal. Although Cipher escapes, Dom vows to protect his new son,
naming the boy Brian after his brother - in - law and best friend.
</item 48>

<item 49>
Marcel Bozzuffi
Marcel Bozzuffi (28 October 19281 February 1988) was a French film actor, perhaps best remembered for his role as a brutal hitman in the Oscar-winning American
film "The French Connection". In 1963, he married French actress Françoise Fabian.
</item 49>

<item 50>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 50>

<item 51>
Father Brown, Detective
Father Brown, Detective is a 1934 American mystery film directed by Edward Sedgwick and starring Walter Connolly, Paul Lukas and Gertrude Michael. It is based
on the Father Brown story "The Blue Cross" by G.K. Chesterton, a story which also informed the 1954 film "Father Brown" with Alec Guinness and Peter Finch.
</item 51>

<item 52>
God's House (film)
The film follows Norman H. Gershman, an American photographer as he travels to Albania, a mostly Muslim country, interviewing and photographing families who
rescued Jews during World War II. Along the way Gershman meets Rexhep Hoxha, a Muslim shopkeeper. Rexhep seeks to fulfill a promise made by his father to the
Jewish family they sheltered during Nazi occupation. With Gershman's help, Rexhep embarks on a journey across cultural and religious divides to return a set of
mysterious books written in Hebrew to the original owners. On his quest, Rexhep discovers the unknown story of his father’s astonishing act of bravery and
selflessness.
</item 52>

<item 53>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 53>

<item 54>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 54>

<item 55>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 55>

<item 56>
List of Charlie and the Chocolate Factory characters
The character was played by David Kelly in the 2005 film adaptation, Charlie and the Chocolate Factory. Veteran actor Gregory Peck was originally selected to
play the role, but he died in 2003 before filming began. This version of the character is written as more calm than the 1971 version. An original backstory to
Grandpa Joe's past was added to Tim Burton's film, wherein it is said that Joe worked for Wonka until the latter fired all his workers from his factory due to
constant corporate espionage by rival confectionery manufacturers. When he returns to the factory with Charlie for the tour, Wonka asks if he was a spy working
for a competing factory before he humbly welcomes him back.
</item 56>

<item 57>
List of Shrek characters
King Harold (voiced by John Cleese) was the king of Far Far Away, husband of Queen Lillian, father of Princess Fiona, and father in - law of Shrek.
</item 57>

<item 58>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 58>

<item 59>
Mike Medavoy
Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar
Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
</item 59>

<item 60>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 60>

<item 61>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 61>

<item 62>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 62>

<item 63>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 63>

<item 64>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 64>

<item 65>
Al Neri
Albert ``Al ''Neri is a fictional character appearing in Mario Puzo's novel The Godfather and Francis Ford Coppola's trilogy of films based on it. In all three
motion pictures, he is portrayed by actor Richard Bright. He functions as Michael Corleone's personal enforcer and assassin.
</item 65>

<item 66>
Conan the Barbarian (1982 film)
Ideas for a Conan film were proposed as early as 1970; Pressman and associate producer Edward Summer began a concerted effort to get the film made in 1975. It
took them two years to obtain the film rights, after which they recruited Schwarzenegger for the lead role and Oliver Stone to draft a script. Pressman lacked
capital for the endeavor, and in 1979, after having his proposals for investments rejected by the major studios, he sold the project to Dino De Laurentiis.
Milius was appointed as director and he rewrote Stone's script. The final screenplay integrated scenes from Howard's stories and from films such as Kwaidan and
Seven Samurai. Filming took place in Spain over five months in the regions around Madrid and Almería. The sets, designed by Ron Cobb, were based on Dark Age
cultures and Frank Frazetta's paintings of Conan. Milius eschewed optical effects, preferring to realize his ideas with mechanical constructs and optical
illusions.
</item 66>

<item 67>
A Hole in the Head
A Hole in the Head (1959) is a DeLuxe Color comedy film, in CinemaScope, directed by Frank Capra, featuring Frank Sinatra, Edward G. Robinson, Eleanor Parker,
Keenan Wynn, Carolyn Jones, Thelma Ritter, Dub Taylor, Ruby Dandridge, Eddie Hodges, and Joi Lansing, and released by United Artists. It was based upon the play
of the same name by Arnold Schulman.
</item 67>

<item 68>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 68>

<item 69>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 69>

<item 70>
The Motorcycle Diaries (film)
During their expedition, Guevara and Granado encounter the poverty of the indigenous peasants, and the movie assumes a greater seriousness once the men gain a
better sense of the disparity between the ``haves ''(to which they belong) and the obviously exploited`` have - nots'' (who make up the majority of those they
encounter) by traveling on foot. In Chile, for instance, they encounter a penniless and persecuted couple forced onto the road because of their communist
beliefs. In a fire - lit scene, Guevara and Granado ashamedly admit to the couple that they are not out looking for work as well. The duo then accompanies the
couple to the Chuquicamata copper mine, where Guevara becomes angry at the treatment of the workers.
</item 70>

<item 71>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory Theatrical release poster Directed by Tim Burton Produced by Brad Grey Richard D. Zanuck Screenplay by John August Based on
Charlie and the Chocolate Factory by Roald Dahl Starring Johnny Depp Freddie Highmore David Kelly Helena Bonham Carter Noah Taylor Missi Pyle James Fox Deep Roy
Christopher Lee Narrated by Geoffrey Holder Music by Danny Elfman Cinematography Philippe Rousselot Edited by Chris Lebenzon Production companies The Zanuck
Company Plan B Entertainment Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date July 10, 2005 (2005 - 07 - 10) (Grauman's Chinese
Theatre) July 15, 2005 (2005 - 07 - 15) (United States) July 29, 2005 (2005 - 07 - 29) (United Kingdom) Running time 115 minutes Country United States United
Kingdom Language English Budget $150 million Box office $475 million
</item 71>

<item 72>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 72>

<item 73>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 73>

<item 74>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 74>

<item 75>
Queen (band)
Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie"
Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested
"Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first
charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975
which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music
video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early
1980s, Queen were one of the biggest stadium rock bands in the world.
</item 75>

<item 76>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 76>

<item 77>
Il figlioccio del padrino
Il figlioccio del padrino ("The Godson of the Godfather") is a 1973 Italian comedy film directed by Mariano Laurenti. A parody of "The Godfather", it was mainly
shot in Acireale. The film got a good commercial success, grossing about 500 million lire.
</item 77>

<item 78>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 78>

<item 79>
Between Miracles
Between Miracles () is a 1971 Italian commedia all'italiana film written and directed by Italian actor Nino Manfredi, in his debut as feature film director.
</item 79>

<item 80>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 80>

<item 81>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 81>

<item 82>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 82>

<item 83>
Francis I of France
He was a recurring character in the Showtime series The Tudors, opposite Jonathan Rhys Meyers as Henry VIII and Natalie Dormer as Anne Boleyn. Francis is played
by French actor, Emmanuel Leconte.
</item 83>

<item 84>
Play the Game (song)
"Play the Game" is a song by British rock band Queen, written by Freddie Mercury. It is the first track on the first side of their 1980 album "The Game". It
also appears on their "Greatest Hits" album. The single was a hit in the UK, reaching #14 in the charts, and in the US it peaked at #42.
</item 84>

<item 85>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 85>

<item 86>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 86>

<item 87>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 87>

<item 88>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 88>

<item 89>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 89>

<item 90>
Tom Hagen
Thomas ``Tom ''Hagen is a fictional character in Mario Puzo's novel Godfather and Francis Ford Coppola's films The Godfather and The Godfather Part II. He is
portrayed by Robert Duvall in the films.
</item 90>

<item 91>
The Punisher (2004 film)
The Punisher is a 2004 American action film based on the Marvel Comics character of the same name, starring Thomas Jane as the antihero Frank Castle / The
Punisher and John Travolta as Howard Saint, a money launderer who orders the death of Castle's entire family.
</item 91>

<item 92>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 92>

<item 93>
Black God, White Devil
Black God, White Devil (; literally, God and the Devil in the Land of the Sun) is a 1964 Brazilian film directed and written by Glauber Rocha. The film stars
Othon Bastos, Maurício do Valle, Yoná Magalhães, and Geraldo Del Rey. It belongs to the Cinema Novo movement, addressing the socio-political problems of 1960s
Brazil. The film was released on DVD in North America for the first time by Koch-Lorber Films.
</item 93>

<item 94>
A Letter to Freddy Buache
A Letter to Freddy Buache () is a 1982 French short documentary film directed by Jean-Luc Godard and addressed to the Swiss film critic Freddy Buache. It was
screened in the Un Certain Regard section at the 1982 Cannes Film Festival.
</item 94>

<item 95>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 95>

<item 96>
Marcus Álvarez
Marcus Álvarez is a fictional character on the FX television series Sons of Anarchy and its spinoff Mayans MC, played by Emilio Rivera. He initially serves as
an antagonist on the show but gradually comes to a less hostile relation with the Sons of Anarchy. He is the leader of the Mayans, a Mexican - American outlaw
motorcycle club.
</item 96>

<item 97>
Aces Go Places (film series)
The films star Sam Hui as King Kong, a master thief and martial arts expert who is aided by his bumbling sidekick, Detective Albert "Baldy" Au, portrayed by
Karl Maka.
</item 97>

<item 98>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 98>

<item 99>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 99>

<item 100>
John Cazale
John Holland Cazale (/ kəˈzeɪl /; Italian pronunciation: (kaˈdzaːle); August 12, 1935 -- March 13, 1978) was an American actor. He appeared in five films over a
period of six years, all of which were nominated for the Academy Award for Best Picture: The Godfather, The Conversation, The Godfather Part II, Dog Day
Afternoon, and The Deer Hunter. He appeared in archival footage in The Godfather Part III, also nominated for Best Picture, making him the only actor to have
this multi-film distinction. From his start as a theater actor, he became one of Hollywood's premier character actors, starting with his role as the doomed,
weak - minded Fredo Corleone opposite longtime friend Al Pacino in Francis Ford Coppola's film The Godfather and its 1974 sequel. Cazale chose to continue
acting despite being diagnosed with lung cancer. He died in New York City on March 13, 1978, shortly after completing his role in The Deer Hunter.
</item 100>
=== END ITEM id=854ebdbcba0c9382 ===

=== ITEM id=81c0557fc20981cc ===
Gold sentences and facts:
Sentence 0: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 0.0: The word "Slavs" was used in the national anthem of the Slovak Republic from 1939 to 1945.
  Fact 0.1: The word "Slavs" was used in the national anthem of Yugoslavia from 1943 to 1992.
  Fact 0.2: The word "Slavs" was used in the national anthem of the Federal Republic of Yugoslavia from 1992 to 2003.
  Fact 0.3: The word "Slavs" was used in the national anthem of Serbia and Montenegro, later, from 2003 to 2006.
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice.
  Fact 1.1: Tito's offer applied if Dubček needed help in facing down the Soviets.
  Fact 1.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 1.3: Tito removed the generals in the aftermath of the invasion of Czechoslovakia.
  Fact 1.4: Tito removed the generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 2.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 2.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 2.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President.
  Fact 2.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 2.4: As National Guardsmen, soldiers are under the authority of the governor of their state or territory.
  Fact 2.5: When activated, National Guard soldiers serve as a reserve of the U.S. Army under the authority of the President.
Sentence 3: Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
  Fact 3.0: Ivo Werner was born on 19 August 1960.
  Fact 3.1: Ivo Werner is a former professional tennis player.
  Fact 3.2: Ivo Werner was originally from Czechoslovakia.
  Fact 3.3: Ivo Werner competed for both Czechoslovakia and West Germany.
  Fact 3.4: Ivo Werner is now a tennis coach.
  Fact 3.5: Ivo Werner immigrated to West Germany in 1982.
  Fact 3.6: Ivo Werner got citizenship two years later.

Retrieved items:
<item 1>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 1>

<item 2>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 2>

<item 3>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 3>

<item 4>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 4>

<item 5>
United States Army
Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air
Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers
unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen
under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
</item 5>

<item 6>
Paul Bader
Paul Bader (20 July 1883 – 28 February 1971) was a "General der Artillerie" (lieutenant general) of the Wehrmacht during World War II who commanded the 2nd
Motorized Infantry Division in the invasions of Poland and France then served as a corps commander and as Military Commander in Serbia. During his time in
occupied Yugoslavia troops under his command engaged in several major anti-Partisan operations, within both the Territory of the Military Commander in Serbia
and in the Independent State of Croatia.
</item 6>

<item 7>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 7>

<item 8>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 8>

<item 9>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 9>

<item 10>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 10>
=== END ITEM id=81c0557fc20981cc ===
