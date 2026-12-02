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

=== ITEM id=274e58ea495263e3 ===
Gold sentences and facts:
Sentence 0: Václav Havel (] ; 5 October 193618 December 2011) was a Czech writer and former dissident, who served as the 1st President of the Czech Republic from 1993 to 2003.
  Fact 0.0: Václav Havel was born on 5 October 1936.
  Fact 0.1: Václav Havel died on 18 December 2011.
  Fact 0.2: Václav Havel was a Czech writer.
  Fact 0.3: Václav Havel was a former dissident.
  Fact 0.4: Václav Havel served as the 1st President of the Czech Republic.
  Fact 0.5: Václav Havel served as President of the Czech Republic from 1993 to 2003.
Sentence 1: Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.
  Fact 1.0: Penelope Fitzgerald was born on 17 December 1916.
  Fact 1.1: Penelope Fitzgerald died on 28 April 2000.
  Fact 1.2: Penelope Fitzgerald was English.
  Fact 1.3: Penelope Fitzgerald was a Booker Prize-winning novelist.
  Fact 1.4: Penelope Fitzgerald was a poet.
  Fact 1.5: Penelope Fitzgerald was an essayist.
  Fact 1.6: Penelope Fitzgerald was a biographer.

Retrieved items:
<item 1>
Theatre Organization of Cyprus (THOC), founded in 1970, promotes theatre and international artistic relations; it is governed by a presidentially appointed
board. Copenhagen’s Tivoli Concert Hall, designed by Frits Schlegel and Hans Hansen, opened in 1956. Czech dissident, playwright and writer Václav Havel became
Czechoslovakia’s last president (1989–92) and the Czech Republic’s first (1993–2003). A
</item 1>

<item 2>
Ela, Hela and The Hitch
Ela, Hela, and the Hitch is a play by Václav Havel.

 The play was written for the Artistic Director of the Theatre on the Balustrade, Ivan Vyskočil, as part of a longer evening, entitled "Hitchhiking".

 Along with "Ela, Hela, and the Hitch", Havel also wrote a sketch called "Motormorphosis".

 Reportedly, Vyskočil altered Havel’s sketches for the performance, though the original text was discovered by a Czech theater scholar, Lenka Jungmannová.

 "Motormorphosis", in a translation by Carol Rocamora, was performed at the Havel Festival in 2006, a world premiere of the text as written.

 "Ela, Hela, and the Hitch" premiered in an English translation by Edward Einhorn following a revival of "Motormorphosis" at New York’s Bohemian National Hall
in 2011.
</item 2>

<item 3>
Václav Havel
Václav Havel (] ; 5 October 193618 December 2011) was a Czech writer and former dissident, who served as the 1st President of the Czech Republic from 1993 to
2003.

 Prior to that he also served as the last president of Czechoslovakia from 1989 until its dissolution in 1992.

 As a writer of Czech literature, he is known for his plays, essays, and memoirs.
</item 3>

<item 4>
Vaněk plays
The Vaněk plays are a set of plays to which the character Ferdinand Vaněk is central.

 Vaněk first appeared in the play "Audience" by Václav Havel.

 He subsequently appeared in three other plays by Havel ("Protest", "Unveiling", and "Dozens of Cousins"), as well as plays by his friends and colleagues,
including Pavel Landovský and Tom Stoppard.
</item 4>

<item 5>
William Pynchon
William Pynchon (October 11, 1590 – October 29, 1662) was an English colonist and fur trader in North America best known as the founder of Springfield,
Massachusetts, USA.

 He was also a colonial treasurer, original patentee of the Massachusetts Bay Colony, and the iconoclastic author of the New World's first banned book.

 An original settler of Roxbury, Massachusetts, Pynchon became dissatisfied with that town's notoriously rocky soil and in 1635, led the initial settlement
expedition to Springfield, Hampden County, Massachusetts, where he found exceptionally fertile soil and a fine spot for conducting trade.

 In 1636, he returned to officially purchase its land, then known as "Agawam."

 In 1640, Springfield was officially renamed after Pynchon's home village, now a suburb of Chelmsford in Essex, England — due to Pynchon's grace following a
dispute with Hartford, Connecticut's Captain John Mason over, essentially, whether to treat local natives as friends or enemies.

 (Pynchon was a man of peace and also very business-minded — thus he advocated for friendship with the region's natives.)
</item 5>

<item 6>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 6>

<item 7>
Kate Winslet, a British actress and singer, debuted as Juliet Hulme in *Heavenly Creatures* (1994). Her early films included *Sense and Sensibility* (1995),
earning a Best Supporting Actress Oscar nomination; *Jude* and *Hamlet* (1996); and *Titanic* (1997), which brought Best Actress nominations from the Academy,
Golden Globe, and Screen Actors Guild Awards.
</item 7>

<item 8>
Tereza Vilišová
Tereza Vilišová (born 1981) is a Czech actress.

 She won the Alfréd Radok Award for Best Actress in 2013 for her role of "Amy" in the D C Jackson play "My Romantic History" at the Divadlo Petra Bezruče in
Ostrava.

 At the 2013 Thalia Awards she won the category of Best Actress in a Play for the same work.

 Vilišová joined Prague's National Theatre in 2015.
</item 8>

<item 9>
Kate Atkinson’s 2015 *A God in Ruins*, companion to *Life After Life*, follows Teddy Todd in WWII and won the Costa Novel Award. Other works include John
Howard’s Central/Eastern European fiction; Conrad’s *Heart of Darkness*, Marlow’s Congo voyage and Kurtz obsession; Keri Hulme’s Booker-winning *The Bone
People*; Karen Joy Fowler’s PEN/Faulkner-winning, Booker-shortlisted *We Are All Completely Beside Ours
</item 9>

<item 10>
Václav Havel Tribute Concert
Tribute to Václav Havel (Czech: Pocta Václavu Havlovi) was an event held in memory of Václav Havel, the last Czechoslovak and the first Czech President, writer,
playwright and human rights activist.

 The concert took place in Lucerna Music Bar in Prague on 23 December 2011.

 Václav Havel died on Sunday 18 December 2011 at 10:15 a.m.
</item 10>

<item 11>
The Pig, or Václav Havel's Hunt for a Pig
The Pig, or Václav Havel's Hunt for a Pig is the final work by Václav Havel, co-authored by Vladimír Morávek.

 The English translation is by Edward Einhorn .

 Originally a short dialogue from 1987 (entitled simply "The Pig") and printed in a samizdat, the piece is a comic (and true) story of Václav Havel’s efforts to
hold a pig roast for his friends.
</item 11>

<item 12>
Czech presidential election, 1993
The 1993 Czech presidential election was held on 26 January 1993 to elect the first President of independent Czech Republic.

 The first election was done indirectly by the members of the Czech Republic Parliament.

 Václav Havel was elected President.

 The election was complicated only by attacks of Republicans against Havel and by bomb threat to the Parliament.
</item 12>

<item 13>
Václav Havel Human Rights Prize
The Václav Havel Human Rights Prize is an annual €60,000 award established in 2013 by the Parliamentary Assembly of the Council of Europe, the Václav Havel
Library and the Charta 77 Foundation, to honour "outstanding" civil society action in defence of human rights, in Europe and beyond.
</item 13>

<item 14>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 14>

<item 15>
Aphra Behn
Aphra Behn ( ; 14 December 1640?

 (baptismal date)–16 April 1689) was a British playwright, poet, translator and fiction writer from the Restoration era.

 As one of the first English women to earn her living by her writing, she broke cultural barriers and served as a literary role model for later generations of
women authors.

 Rising from obscurity, she came to the notice of Charles II, who employed her as a spy in Antwerp.

 Upon her return to London and a probable
</item 15>

<item 16>
Letters to Olga
Letters to Olga ("Czech:Dopisy Olze") is a book of compiled letters written by Czech playwright, dissident, and future president, Václav Havel to his wife Olga
Havlová during his nearly four-year imprisonment from May 1979 to March 1983.

 (Havel was released when he came down with a high fever and received a medical discharge).

 Havel was imprisoned by the communist regime of then Czechoslovakia for being one of the leaders of The Committee for the Defense of the Unjustly Prosecuted
(VONS) - most of whom had been signatories of the human rights document Charter 77.
</item 16>

<item 17>
Elswyth Thane
Helen Elswyth Thane Ricker Beebe (May 16, 1900 – July 31, 1984) was an American romance novelist.

 Born in Burlington, Iowa, she was the daughter of a local teacher and high school principal.

 The family moved to New York City in 1918, and "Helen Ricker" changed her name to "Elswyth Thane".

 She began working as a freelance writer in the 20s, and became a newspaper writer and a Hollywood screenwriter.

 Her first novel, "Riders of the Wind", was published in 1926.

 Her novel, "The Tudor Wench", about Elizabeth I of England, was made into a play.

 She was a collector of scarves.
</item 17>

<item 18>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 18>

<item 19>
Isobel Pravda
Isobel Pravda is an English actress and the granddaughter of Czech actors George Pravda and Hana Maria Pravda.
</item 19>

<item 20>
Truth prevails
"Truth prevails" (Czech: "Pravda vítězí" , Slovak: "Pravda víťazí" , Latin: "Veritas vincit" ) was a motto inscribed on the banner of the President of
Czechoslovakia, still used today on the banner of the President of the Czech Republic.

 The banner of the President is one of the national symbols according to the Czech Constitution.

 The phrase also appears along the base of the Jan Hus Memorial in Prague.

 The motto is believed to be derived from Jan Hus' phrase "Seek the truth, hear the truth, learn the truth, love the truth, speak the truth, hold the truth and
defend the truth until death".

 "Truth prevails" was adopted as motto by the first President of Czechoslovakia Tomáš Garrigue Masaryk in 1918 and then echoed in Václav Havel's notion of "life
in truth" and in his famous statement "Truth and love must prevail over lies and hatred" (Czech: "Pravda a láska musí zvítězit nad lží a nenávistí" ).
</item 20>
=== END ITEM id=274e58ea495263e3 ===

=== ITEM id=27a155a2974f4edd ===
Gold sentences and facts:
Sentence 0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year , Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years , Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ; Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
  Fact 0.0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982.
  Fact 0.1: Tim Burton wrote the poem in 1982 while he was working as an animator at Walt Disney Feature Animation.
  Fact 0.2: Walt Disney Studios began to consider developing The Nightmare Before Christmas in the same year as the success of Vincent.
  Fact 0.3: Walt Disney Studios considered developing The Nightmare Before Christmas as either a short film or a 30-minute television special.
  Fact 0.4: Tim Burton's thoughts regularly returned to The Nightmare Before Christmas over the years.
  Fact 0.5: Tim Burton made a development deal with Disney in 1990.
  Fact 0.6: Production of The Nightmare Before Christmas started in July 1991 in San Francisco.
  Fact 0.7: Disney released The Nightmare Before Christmas through its Touchstone Pictures banner.
  Fact 0.8: Disney released the film through Touchstone because the studio believed the film would be 'too dark and scary for kids'.

Retrieved items:
<item 1>
The Nightmare Before Christmas
Nightmare marked Burton 's third film in a row to have a Christmas setting . Burton could not direct because of his commitment to Batman Returns and he did not
want to be involved with `` the painstakingly slow process of stop motion '' . To adapt his poem into a screenplay , Burton approached Michael McDowell , his
collaborator on Beetlejuice . McDowell and Burton experienced creative differences , which convinced Burton to make the film as a musical with lyrics and
compositions by frequent collaborator Danny Elfman . Elfman and Burton created a rough storyline and two - thirds of the film 's songs . Elfman found writing
Nightmare 's eleven songs as `` one of the easiest jobs I 've ever had . I had a lot in common with Jack Skellington . '' Caroline Thompson still had yet to be
hired to write the screenplay . With Thompson 's screenplay , Selick stated , `` there are very few lines of dialogue that are Caroline 's . She became busy on
other films and we were constantly rewriting , re-configuring and developing the film visually . ''
</item 1>

<item 2>
The Nightmare Before Christmas
Other songs included are original holiday songs changed to incorporate the theme of the movie . The last song on the list , however , is the soundtrack for the
Disneyland Haunted Mansion Holiday ride . Release ( edit ) Disney decided to release the film under their Touchstone Pictures banner because they thought the
film would be `` too dark and scary for kids '' , Selick remembered . `` Their biggest fear , and why it was kind of a stepchild project , ( was ) they were
afraid of their core audience hating the film and not coming . '' To convey Burton 's involvement and attract a wider audience , Disney marketed the film as Tim
Burton 's The Nightmare Before Christmas . Burton explained that , `` ... it turned more into more of a brand - name thing , it turned into something else ,
which I 'm not quite sure about . '' The film premiered at the New York Film Festival on October 9 , and was given a limited release on October 15 , 1993 ,
before its wide theatrical release on October 29 .
</item 2>

<item 3>
Coco (2017 film)
's animated fantasy films American computer - animated films American films American adventure comedy films American comedy - drama films American fantasy -
comedy films American ghost films American musical comedy films American musical fantasy films Animated comedy films Animated coming - of - age films Animated
musical films Animated films about revenge Children 's fantasy films Cultural depictions of Frida Kahlo Day of the Dead films Films about the afterlife Films
about children Films about families Films about music and musicians Films about old age Films about revenge Films featuring anthropomorphic characters Films set
in Mexico Films scored by Michael Giacchino Films directed by Lee Unkrich IMAX films Pixar animated films Walt Disney Pictures films Best Animated Feature Film
Golden Globe winners Hidden categories : CS1 maint : Unrecognized language Wikipedia semi-protected pages All articles with unsourced statements Articles with
unsourced statements from December 2017 Articles to be expanded from December 2017 All articles to be expanded Articles using small message boxes Articles with
hAudio microformats Album infoboxes lacking a cover Music infoboxes with deprecated parameters Articles with unsourced statements from October 2017 Wikipedia
articles needing clarification from December 2017 Articles containing potentially dated statements from January 2018 All articles containing potentially dated
statements Talk View source Contents About Wikipedia
</item 3>

<item 4>
The Nightmare Before Christmas
( 2007 ) People Executives Edwin Catmull Roy Conli Roy E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David
Stainton Disney 's Nine Old Men Les Clark Marc Davis Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related
topics History Disney animators ' strike Disney Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System
Disney Animation : The Illusion of Life Multiplane camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking
Sleeping Beauty ( 2009 ) Other Disney animation units Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar
Animation Studios Circle 7 ( defunct ) Miscellaneous Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated
features unproduced Oswald the Lucky Rabbit Mickey Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage
of Sinbad ( 1973 ) Doc Savage : The Man of Bronze ( 1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 4>

<item 5>
The Nightmare Before Christmas
'' Categories : 1993 films English - language films The Nightmare Before Christmas 1993 animated films 1990s American animated films American 3D films American
films American animated fantasy films American Christmas films Animated musical films Dark fantasy films Directorial debut films Disney animated films Films
about Halloween Films featuring anthropomorphic characters Films based on poems Films directed by Henry Selick Films scored by Danny Elfman Musical fantasy
films Parallel universes in fiction Santa Claus in film Screenplays by Caroline Thompson Witchcraft in film Touchstone Pictures animated films Walt Disney
Pictures films Films produced by Denise Di Novi Stop - motion animated films Hidden categories : CS1 maint : BOT : original - url status unknown Use mdy dates
from September 2014 Good articles Talk Contents About Wikipedia Wikiquote Български Brezhoneg Català Čeština Corsu Cymraeg Dansk Deutsch Español Euskara فارسی
Français Gaeilge Galego Հայերեն Hrvatski Bahasa Indonesia Íslenska Italiano עברית Magyar Македонски Nederlands 日本 語 Norsk Polski
</item 5>

<item 6>
The Nightmare Before Christmas
The Nightmare Before Christmas - wikipedia The Nightmare Before Christmas Jump to : navigation , search This article is about the film . For other uses , see
The Nightmare Before Christmas ( disambiguation ) . The Nightmare Before Christmas Theatrical release poster Directed by Henry Selick Produced by Tim Burton
Denise Di Novi Screenplay by Caroline Thompson Story by Michael McDowell ( adaptation ) Based on Story and characters by Tim Burton Starring Chris Sarandon
Danny Elfman Catherine O'Hara William Hickey Glenn Shadix Paul Reubens Ken Page Ed Ivory Music by Danny Elfman Cinematography Pete Kozachik Edited by Stan Webb
Production companies Touchstone Pictures Skellington Productions Distributed by Buena Vista Pictures Release date October 29 , 1993 ( 1993 - 10 - 29 ) Running
time 76 minutes Country United States Language English Budget $18 million Box office $76.2 million The Nightmare Before Christmas ( also known as Tim Burton 's
The Nightmare Before Christmas ) is a 1993 American stop - motion animated musical dark fantasy film directed by Henry Selick , and produced and conceived by
Tim Burton .
</item 6>

<item 7>
The Nightmare Before Christmas
Jump up ^ `` The Nightmare Before Christmas ( Special Edition ) '' . Amazon.com . Retrieved September 26 , 2008 . Jump up ^ `` The Nightmare Before Christmas (
2 - Disc Collector 's Edition + Digital Copy ) '' . Amazon.com . Retrieved September 26 , 2008 . Jump up ^ `` The Nightmare Before Christmas ( Blu - ray ) +
Digital Copy ( 1993 ) '' . Amazon.com . Retrieved October 15 , 2008 . Jump up ^ `` ' The Nightmare Before Christmas - 3D ' Dated and Detailed for Blu - ray 3D !
'' . highdefdigest.com . Jump up ^ Ramin Setoodeh , `` Haunted Parks '' , Newsweek 144.16 ( October 18 , 2004 ) : 73 . Jump up ^ Frederick J. Augustyn ,
Dictionary of Toys and Games in American Popular Culture ( Haworth Press , 2004 ) , 18 .
</item 7>

<item 8>
The Nightmare Before Christmas
The film was met with both critical and financial success , grossing over $76 million during its initial run . It was nominated for the Academy Award for Best
Visual Effects , a first for an animated film . The film has since been reissued by Walt Disney Pictures , and was re-released annually in Disney Digital 3 - D
from 2006 until 2009 , making it the first stop - motion animated feature to be entirely converted to 3D . Contents ( hide ) 1 Plot 2 Voice cast 3 Production
3.1 Development 3.2 Filming 4 Soundtracks 5 Release 5.1 Home media 5.2 Marketing 6 Reception 6.1 Box office 6.2 Critical response 6.3 Accolades 7 Possible
sequel 8 Related media 9 See also 10 Notes 11 References 12 Further reading 13 External links Plot ( edit ) Halloween Town is a fantasy world filled with
citizens such as deformed monsters , ghosts , ghouls , goblins , zombies , mummies , vampires , werewolves , and witches .
</item 8>

<item 9>
The Nightmare Before Christmas
EGM Media , LLC . December 1993 . p. 357 . Jump up ^ Henry Selick , Pete Kozachik , DVD audio commentary , 2000 , Walt Disney Studios Home Entertainment Jump up
^ Richard Rickitt , Special Effects : The History and Technique ( Watson - Guptill , 2000 ) , 159 - 160 . Jump up ^ Maureen Furniss , Art in motion : animation
aesthetics ( 1998 ) , 168 . Jump up ^ James Montgomery ( August 28 , 2006 ) . `` Fall Out Boy , Panic , Marilyn Manson Add To New ' Nightmare Before Christmas '
Soundtrack '' . MTV News . Retrieved November 29 , 2008 . Jump up ^ Scott Collura ( October 20 , 2006 ) . `` The Nightmare Before Christmas 3 - D : 13 Years and
Three Dimensions Later '' . IGN . Retrieved September 2 , 2012 . Jump up ^ John Evan Prook ( August 18 , 1993 ) . `` Christmas comes to N.Y. Film Fest '' .
Variety .
</item 9>

<item 10>
The Nightmare Before Christmas
He created concept art and storyboards for the project in collaboration with Rick Heinrichs , who also sculpted character models ; Burton later showed his and
Heinrichs ' works - in - progress to Henry Selick , also a Disney animator at the time . After the success of Vincent in 1982 , Disney started to consider
developing The Nightmare Before Christmas as either a short film or 30 - minute holiday television special . However , the project 's development eventually
stalled , as its tone seemed `` too weird '' to the company . As Disney was unable to `` offer his nocturnal loners enough scope '' , Burton was fired from the
studio in 1984 , and went on to direct the commercially successful films Beetlejuice and Batman . Director Henry Selick ( left ) and producer Tim Burton ( right
) on the Nightmare Before Christmas set . Over the years , Burton regularly thought about the project . In 1990 , Burton found out that Disney still owned the
film rights . He and Selick committed to produce a full - length film with the latter as director . Disney was looking forward to Nightmare `` to show
capabilities of technical and storytelling achievements that were present in Who Framed Roger Rabbit . ''
</item 10>

<item 11>
The Nightmare Before Christmas
It 's more like a borrow - it - and - give - it - a-weird - twist - kind - of - thing '' . Los Angeles Times . Retrieved September 25 , 2016 . Jump up ^ `` BV
toons up down under '' . Variety . February 18 , 1993 . Retrieved September 26 , 2008 . ^ Jump up to : David Helpern ( December 1994 ) . `` Animated Dreams '' ,
Sight & Sound , pp. 33 -- 37 . Retrieved on September 26 , 2008 . Jump up ^ Jones , Bill ( October 22 , 1993 ) . `` He Kept His Nightmare Alive '' . The Phoenix
Gazette . ^ Jump up to : Scott Collura ( October 20 , 2006 ) . `` The Nightmare Before Christmas 3 - D : 13 Years and Three Dimensions Later '' . IGN .
Retrieved September 27 , 2008 . Jump up ^ `` Nightmare : Truly the Stuff of Dreams '' . Electronic Gaming Monthly ( 53 ) . EGM Media , LLC . December 1993 .
</item 11>

<item 12>
The Nightmare Before Christmas
of the King ( 2003 ) Spider - Man 2 ( 2004 ) Batman Begins ( 2005 ) Superman Returns ( 2006 ) Enchanted ( 2007 ) The Curious Case of Benjamin Button ( 2008 )
Watchmen ( 2009 ) Alice in Wonderland ( 2010 ) Harry Potter and the Deathly Hallows -- Part 2 ( 2011 ) Life of Pi ( 2012 ) Her ( 2013 ) The Hobbit : The Battle
of the Five Armies ( 2014 ) Cinderella ( 2015 ) The Jungle Book ( 2016 ) Disney Christmas films Theatrical shorts Empty Socks ( 1927 ) Mickey 's Orphans ( 1931
) Santa 's Workshop ( 1932 ) Mickey 's Good Deed ( 1932 ) The Night Before Christmas ( 1933 ) Broken Toys ( 1935 ) Toy Tinkers ( 1949 ) Pluto 's Christmas Tree
( 1952 ) The Small One ( 1978 ) Mickey 's Christmas Carol ( 1983 ) The Little Matchgirl ( 2006 ) Olaf 's Frozen Adventure ( 2017 ) Theatrical
</item 12>

<item 13>
The Nightmare Before Christmas
`` I think those are some of the most inventive moments in cartoon history , in no way racist , even though he was sometimes a villain . We went with Ken Page ,
who is a black singer , and he had no problem with it '' . Accolades ( edit ) The film was nominated for both the Academy Award for Best Visual Effects and the
Hugo Award for Best Dramatic Presentation . Nightmare won the Saturn Award for Best Fantasy Film , while Elfman won Best Music . Selick and the animators were
also nominated for their work . Elfman was nominated for the Golden Globe Award for Best Original Score . Most recently , the film ranked # 1 on Rotten Tomatoes
' `` Top 25 Best Christmas Movies '' list . The film is recognized by American Film Institute in these lists : 2008 : AFI 's 10 Top 10 : Nominated Animation
Film Possible sequel ( edit ) In 2001 , Disney began to consider producing a sequel , but rather than using stop motion , Disney wanted to use computer
animation . Burton convinced Disney to drop the idea .
</item 13>

<item 14>
Alice in Wonderland (1951 film)
) Pooh 's Heffalump Movie ( 2005 ) Bambi II ( 2006 ) Planes ( 2013 ) Planes : Fire & Rescue ( 2014 ) Other Disney units films The Nightmare Before Christmas (
1993 ) James and the Giant Peach ( 1996 ) Doug 's 1st Movie ( 1999 ) Recess : School 's Out ( 2001 ) Teacher 's Pet ( 2004 ) A Christmas Carol ( 2009 ) Gnomeo &
Juliet ( 2011 ) Mars Needs Moms ( 2011 ) Frankenweenie ( 2012 ) Strange Magic ( 2015 ) Related lists Unproduced films Book Walt Disney Animation Studios List of
feature films Released Snow White and the Seven Dwarfs ( 1937 ) Pinocchio ( 1940 ) Fantasia ( 1940 ) Dumbo ( 1941 ) Bambi ( 1942 ) Saludos Amigos ( 1942 ) The
Three Caballeros ( 1944 ) Make Mine Music ( 1946 ) Fun and Fancy Free ( 1947 ) Melody Time ( 1948 ) The Adventures of Ichabod
</item 14>

<item 15>
The Nightmare Before Christmas
Nightmare Before Christmas Behind The Scenes A time lapse of the stop - motion animation process . Tim Burton 's The Nightmare Before Christmas Characters (
Jack Skellington ) Film The Nightmare Before Christmas Video games Oogie 's Revenge The Pumpkin King Kingdom Hearts Music The Nightmare Before Christmas
Nightmare Revisited `` This Is Halloween '' Attraction Haunted Mansion Holiday Portal Films directed by Henry Selick The Nightmare Before Christmas ( 1993 )
James and the Giant Peach ( 1996 ) Monkeybone ( 2001 ) Moongirl ( 2005 ) Coraline ( 2009 ) The Shadow King ( TBA ) Tim Burton Filmography Frequent collaborators
Unproduced projects Tim Burton Productions Directorial works Feature films Pee - wee 's Big Adventure ( 1985 ) Beetlejuice ( 1988 ) Batman ( 1989 ) Edward
Scissorhands ( 1990 ) Batman Returns ( 1992 ) Ed Wood ( 1994 ) Mars Attacks ! ( 1996 ) Sleepy Hollow ( 1999 ) Planet of the Apes ( 2001 ) Big Fish ( 2003 )
Charlie and the Chocolate Factory ( 2005 ) Corpse Bride ( 2005 ) Sweeney Todd : The
</item 15>

<item 16>
The Nightmare Before Christmas
It tells the story of Jack Skellington , a resident from `` Halloween Town '' who stumbles through a portal to `` Christmas Town '' and decides to celebrate the
holiday , with some dastardly and comical consequences . Danny Elfman wrote the songs and score , and provided the singing voice of Jack . The principal voice
cast also includes Chris Sarandon , Catherine O'Hara , William Hickey , Ken Page , Paul Reubens , and Glenn Shadix . The Nightmare Before Christmas originated
in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year ,
Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years ,
Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ;
Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
</item 16>

<item 17>
The Nightmare Before Christmas
This dazzling mix of fun and fright also explodes the notion that animation is kid stuff. ... It 's 74 minutes of timeless movie magic . '' James Berardinelli
stated `` The Nightmare Before Christmas has something to offer just about everyone . For the kids , it 's a fantasy celebrating two holidays . For the adults ,
it 's an opportunity to experience some light entertainment while marveling at how adept Hollywood has become at these techniques . There are songs , laughs ,
and a little romance . In short , The Nightmare Before Christmas does what it intends to : entertain . '' Desson Thomson of The Washington Post enjoyed
stylistic features in common with Oscar Wilde , German Expressionism , the Brothers Grimm and The Cabinet of Dr. Caligari . Michael A. Morrison discusses the
influence of Dr. Seuss ' How the Grinch Stole Christmas ! on the film , writing that Jack parallels the Grinch and Zero parallels Max , the Grinch 's dog .
Philip Nel writes that the film `` challenges the wisdom of adults through its trickster characters '' , contrasting Jack as a `` good trickster '' with Oogie
Boogie , whom he also compares with Dr.
</item 17>

<item 18>
The Nightmare Before Christmas
The Nightmare Before Christmas was reissued by Disney under the Walt Disney Pictures banner and re-released on October 20 , 2006 , with conversion to Disney
Digital 3 - D. Industrial Light & Magic assisted in the process . The film subsequently received annually releases in October 2007 and 2008 . The El Capitan
Theatre in Hollywood , California has been showing the film in 4 - D screenings annually in October , ending on Halloween , since 2010 . The reissues have led
to a reemergence of 3 - D films and advances in RealD Cinema . Home media ( edit ) With years of successful home video sales , Nightmare subsequently achieved
the ranks of a cult film . Touchstone Home Video first released the film on VHS on September 30 , 1994 , and on DVD on December 2 , 1997 . The DVD release
contained no special features . Nightmare was released a second time on October 3 , 2000 as a special edition .
</item 18>

<item 19>
The Nightmare Before Christmas
the Movie : Treasure of the Lost Lamp ( 1990 ) A Goofy Movie ( 1995 ) The Tigger Movie ( 2000 ) Return to Never Land ( 2002 ) The Jungle Book 2 ( 2003 ) Piglet
's Big Movie ( 2003 ) Pooh 's Heffalump Movie ( 2005 ) Bambi II ( 2006 ) Planes ( 2013 ) Planes : Fire & Rescue ( 2014 ) Other Disney units films The Nightmare
Before Christmas ( 1993 ) James and the Giant Peach ( 1996 ) Doug 's 1st Movie ( 1999 ) Recess : School 's Out ( 2001 ) Teacher 's Pet ( 2004 ) A Christmas
Carol ( 2009 ) Gnomeo & Juliet ( 2011 ) Mars Needs Moms ( 2011 ) Frankenweenie ( 2012 ) Strange Magic ( 2015 ) Related lists Unproduced films Book Walt Disney
Animation Studios List of feature films Released Snow White and the Seven Dwarfs ( 1937 ) Pinocchio ( 1940 ) Fantasia ( 1940 ) Dumbo ( 1941 )
</item 19>

<item 20>
The Nightmare Before Christmas
Filming ( edit ) Selick and his team of animators began production in July 1991 in San Francisco , California with a crew of over 120 workers , utilizing 20
sound stages for filming . Joe Ranft was hired from Disney as a storyboard supervisor , while Eric Leighton was hired to supervise animation . At the peak of
production , 20 individual stages were simultaneously being used for filming . In total , there were 109,440 frames taken for the film . The work of Ray
Harryhausen , Ladislas Starevich , Edward Gorey , Étienne Delessert , Gahan Wilson , Charles Addams , Jan Lenica , Francis Bacon , and Wassily Kandinsky
influenced the filmmakers . Selick described the production design as akin to a pop - up book . In addition , Selick stated , `` When we reach Halloween Town ,
it 's entirely German Expressionism . When Jack enters Christmas Town , it 's an outrageous Dr. Seuss-esque setpiece . Finally , when Jack is delivering
presents in the ' Real World ' , everything is plain , simple and perfectly aligned . ''
</item 20>
=== END ITEM id=27a155a2974f4edd ===

=== ITEM id=f6c5b7e65406466c ===
Gold sentences and facts:
Sentence 0: Andrew and Jeremy Get Married is a 2004 British documentary film written and directed by Don Boyd for the BBC.
  Fact 0.0: Andrew and Jeremy Get Married is a 2004 film.
  Fact 0.1: Andrew and Jeremy Get Married is a British documentary film.
  Fact 0.2: Andrew and Jeremy Get Married was written by Don Boyd.
  Fact 0.3: Andrew and Jeremy Get Married was directed by Don Boyd.
  Fact 0.4: Andrew and Jeremy Get Married was made for the BBC.
Sentence 1: The Last Lions is a 2011 African nature documentary film by National Geographic Society, videotaped and directed by Dereck and Beverly Joubert.
  Fact 1.0: The Last Lions is a 2011 film.
  Fact 1.1: The Last Lions is an African nature documentary film.
  Fact 1.2: The Last Lions is by the National Geographic Society.
  Fact 1.3: The Last Lions was videotaped by Dereck and Beverly Joubert.
  Fact 1.4: The Last Lions was directed by Dereck and Beverly Joubert.

Retrieved items:
<item 1>
Andrew and Jeremy Get Married
Andrew and Jeremy Get Married is a 2004 British documentary film written and directed by Don Boyd for the BBC.

 It tells the story of two Englishmen, Andrew Thomas and Jeremy Trafford, as they plan for their commitment ceremony.

 Originally commissioned for the "BBC Storyville" series, the film premiered at the 2004 Toronto International Film Festival.
</item 1>

<item 2>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 2>

<item 3>
The entries highlight acclaimed Israeli cinema: *The Band’s Visit* (2007), directed by Eran Kolirin, and *Hunting Elephants* (2013), Reshef Levi’s crime comedy
starring Sasson Gabai, Moni Moshonov and Patrick Stewart. *Yana’s Friends* (1999) won 10 Ophir Awards and Karlovy Vary’s Crystal Globe. Joseph Cedar won Cannes’
2011 screenplay prize for *Footnote
</item 3>

<item 4>
The entries span film, art, and music: *Cool and the Crazy* (1994) is Ralph Bakshi’s first live-action feature, about an unfaithful 1950s couple; *No eres tú,
soy yo* (2010) is a Mexican remake of an Argentine comedy; and *The Straight Story* (1999) follows Alvin Straight’s 240-mile tractor journey to visit his
estranged, ill brother. Other films include *Lilly the Witch
</item 4>

<item 5>
The entries cover American and British films from 1917–1950, spanning silent adventures, Westerns, musicals, comedies, mysteries, dramas, and film noir. Notable
works include *The Razor’s Edge*, *The Little Foxes*, *The Big House*, and *The Sea Beast*, a commercially successful *Moby-Dick* adaptation with a happy
ending. Directors featured include Arthur Lubin, Millard Webb, Lowell Sherman, Alan Crosland, and Elmer Cl
</item 5>

<item 6>
The entries cover films across action, comedy, romance, horror, and drama. Bruce Willis stars in titles including *Last Man Standing* (a credited *Yojimbo*
remake), *Unbreakable*, *Signs*, and *Die Hard with a Vengeance*. Shyamalan’s *Signs* explores faith and alien encounters; *Unbreakable* launches a superhero
trilogy. Other highlights include *The Whole Nine Yards*, *Striking Distance*, *Mercury Rising
</item 6>

<item 7>
The entries cover diverse films and careers: crime drama *Deadfall* and its *Arsenal* follow-up; *Rogue One*’s rebels stealing Death Star plans; Mel Gibson,
Nicolas Cage, James Garner and Tom Cruise filmographies; Everest disaster drama *Everest*; integration-themed sports films *Remember the Titans* and *McFarland,
USA*; acclaimed *True Grit* and *The Hurt Locker*; espionage film *The Ipcress File*; Vietnam
</item 7>

<item 8>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 8>

<item 9>
Two Brides and a Baby
Two Brides and a Baby is a 2011 Nigerian romantic drama film directed by Teco Benson, starring Keira Hewatch, Kalu Ikeagwu, OC Ukeje, Chelsea Eze, Stella
Damasus-Aboderin and Okey Uzoeshi.

 It premiered on November 17, 2011.

 It received awards and nominations at Africa Movie Academy Awards, Best of Nollywood Awards and Africa Magic Viewers Choice Awards.
</item 9>

<item 10>
A broad film, television, documentary, and industry collection spans silent-era cinema through 2010, covering action, comedy, drama, horror, musicals, noir, and
more. Highlights include *The Razor’s Edge*, *The Little Foxes*, *Die Hard*, *Unbreakable*, *Signs*, *The Straight Story*, *West Side Story*, and *Rogue One*.
Documentaries address music, war, politics, disability, and culture. Profiles feature Bruce Willis, David
</item 10>

<item 11>
Get Married 3
Get Married 3 is an Indonesian romantic comedy directed by Monty Tiwa and released in 2011.

 A sequel to Hanung Bramantyo's "Get Married" and "Get Married 2", it stars Nirina Zubir and Fedi Nuril as a married couple attempting to raise their triplets
while under intense pressure from their family and friends.

 The film was a commercial success and received favourable reviews in "The Jakarta Post" and "Suara Karya".
</item 11>

<item 12>
The Wolf of Wall Street (2013 film)
The film marks the director's fifth collaboration with DiCaprio, after "Gangs of New York" (2002), "The Aviator" (2004), "The Departed" (2006) and "Shutter
Island" (2010), as well as his second collaboration with Winter after the television series "Boardwalk Empire" (2010–14).
</item 12>

<item 13>
The entries cover filmmakers, artists and films. Takeshi Fukunaga’s debut, *Out of My Hand* (2015), won the LA Film Festival’s top prize and earned an
Independent Spirit nomination. Hou Hsiao-hsien, a Taiwan New Wave auteur, won Venice’s Golden Lion and Cannes’ Best Director award; his films include *The
Assassin*, *Dust in the Wind* and *The Time to Live and the Time to Die*. Cinematographer Mark Lee
</item 13>

<item 14>
The entries cover international cinema from silent films through the 1960s, including works about Verdi, Zola and Lucrezia Borgia, and films by Jacques Feyder,
Max Ophüls and Mauritz Stiller. Later highlights include John Steiner’s Italian genre films; Ruggero Deodato’s disputed role directing *Hercules, Prisoner of
Evil* and controversial *Cannibal Holocaust*; Stefan Ruzowitzky’s Oscar-winning *The Counterfeit
</item 14>

<item 15>
The collection spans films and TV from 1947–2010: Bruce Willis’s dramas, action comedies and thrillers include *In Country* (Golden Globe-nominated), *Last Man
Standing* (a *Yojimbo* remake), *The Whole Nine Yards* and *Cop Out*. Other highlights: *The Bears and I*; teen comedies *Can’t Buy Me Love* and *The Night
Before*; *The Country Girl* (Oscar-winning screenplay
</item 15>

<item 16>
The entries cover a wide range of screen works and related subjects: kaiju films including Godzilla: Final Wars, Rebirth of Mothra, and King Kong Escapes;
musicals and romances such as West Side Story, Moonstruck, and Summer Holiday; horror classics including Night of the Living Dead, The Entity, and The Rocky
Horror Picture Show; and dramas such as Lovelace and Rocky V. They also include TV series and films, the interactive game Tender Loving Care,
</item 16>

<item 17>
The entries profile filmmakers, producers, performers, and artists: Tim Bedore is a Chicago-born comedian; Rogue One (2016) depicts rebels stealing Death Star
plans; Frederick K. Keller, Peter Guber, Baltasar Kormákur, Steve Rash, Jonathan Kaplan, Kurt Voss, Jim Sharman, Barry Sandler, and Howard Rosenman are
directors or producers. Other highlights include Titan A.E.’s commercial failure; Vito Russo’s documentary; Scott Free’s founding by the
</item 17>

<item 18>
The Lion (2010 novel)
The Lion is a 2010 novel by American author Nelson DeMille.

 It is the fifth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "Wild Fire".

 The Lion is followed by DeMille’s 2012 novel, "The Panther".
</item 18>

<item 19>
The entries cover silent-era films through 1979, especially American and British comedies, musicals, and romances, featuring performers such as Buster Keaton,
Fred Astaire, Audrey Hepburn, and Elvis Presley. They also profile Sydney singer-songwriter Leah Flanagan and Leo’s Tavern, which helped launch Moya Brennan,
Enya, and Clannad. Theatre, film, and literary subjects include Boucicault’s *The Colleen Bawn*, directors Jules Wright
</item 19>

<item 20>
The Last Lions
The Last Lions is a 2011 African nature documentary film by National Geographic Society, videotaped and directed by Dereck and Beverly Joubert.

 It was shot at the Okavango Delta in Botswana.

 The film premiered at the Palm Springs International Film Festival in January 2011 and was released in select theaters on February 18, 2011.

 The film follows in the tradition of other National Geographic big cat films, such as "India: Land of the Tiger" and "Eye of the Leopard".
</item 20>
=== END ITEM id=f6c5b7e65406466c ===

=== ITEM id=d024857c19669436 ===
Gold sentences and facts:
Sentence 0: `` You 'll Never Find Another Love Like Mine '' ( written by Kenny Gamble & Leon Huff ) is a song performed by R&B singer Lou Rawls on his 1976 album All Things in Time . The song proved to be Rawls ' breakthrough hit , reaching number one on both the R&B and Easy Listening charts as well as number four on the dance chart and number two on the US Billboard Hot 100 , where it was kept from the top spot for two weeks by `` You Should Be Dancing '' by The Bee Gees and `` ( Shake , Shake , Shake ) Shake Your Booty '' by KC and the Sunshine Band , respectively . This was the first and only time that one of Rawls ' records managed to reach Billboard 's pop top ten . It was the first big hit for Philadelphia International to feature the reformulated MFSB , after many of the original members left Gamble and Huff for better opportunities . The song started Rawls ' live shows from 1977 on .
  Fact 0.0: "You'll Never Find Another Love Like Mine" was written by Kenny Gamble and Leon Huff.
  Fact 0.1: "You'll Never Find Another Love Like Mine" is a song performed by R&B singer Lou Rawls.
  Fact 0.2: "You'll Never Find Another Love Like Mine" is on Lou Rawls' 1976 album All Things in Time.
  Fact 0.3: "You'll Never Find Another Love Like Mine" proved to be Rawls' breakthrough hit.
  Fact 0.4: "You'll Never Find Another Love Like Mine" reached number one on the R&B chart.
  Fact 0.5: "You'll Never Find Another Love Like Mine" reached number one on the Easy Listening chart.
  Fact 0.6: "You'll Never Find Another Love Like Mine" reached number four on the dance chart.
  Fact 0.7: "You'll Never Find Another Love Like Mine" reached number two on the US Billboard Hot 100.
  Fact 0.8: On the Billboard Hot 100, "You'll Never Find Another Love Like Mine" was kept from the top spot for two weeks by "You Should Be Dancing" by The Bee Gees and by "(Shake, Shake, Shake) Shake Your Booty" by KC and the Sunshine Band, respectively.
  Fact 0.9: "You'll Never Find Another Love Like Mine" was the first and only time one of Rawls' records managed to reach Billboard's pop top ten.
  Fact 0.10: "You'll Never Find Another Love Like Mine" was the first big hit for Philadelphia International to feature the reformulated MFSB.
  Fact 0.11: Many of the original MFSB members left Gamble and Huff for better opportunities.
  Fact 0.12: The song started Lou Rawls' live shows from 1977 on.

Retrieved items:
<item 1>
You'll Never Find Another Love Like Mine
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
You'll Never Find Another Love Like Mine
Record Research . p. 213 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 04 . Retrieved 2015 - 06 - 07 . Jump up ^ `` Billboard Hot 100 '' . 1976 - 09 - 11 .
Retrieved 2015 - 06 - 07 . Jump up ^ `` The Hits Just Keep On Comin ' : You 'll Never Find Another Love Like Mine '' . Hitsjustkeeponcomin.blogspot.com. 2005 -
01 - 12 . Retrieved 2016 - 10 - 12 . Jump up ^ ( 1 ) Jump up ^ `` Archived copy '' . Archived from the original on June 2 , 2016 . Retrieved October 27 , 2015 .
Jump up ^ `` Image : RPM Weekly - Library and Archives Canada '' . Bac-lac.gc.ca . Retrieved 2016 - 10 - 12 . Jump up ^ Whitburn , Joel ( 2002 ) . Top Adult
Contemporary : 1961 - 2001 . Record Research .
</item 2>

<item 3>
You'll Never Find Another Love Like Mine
You 'll Never Find Another Love Like Mine - wikipedia You 'll Never Find Another Love Like Mine Jump to : navigation , search `` You 'll Never Find Another Love
Like Mine '' Single by Lou Rawls from the album All Things in Time B - side `` Let 's Fall in Love All Over Again '' Released May 1976 Format 7 '' Genre R&B ,
jazz , disco Length 4 : 26 ( album version ) 3 : 36 ( single edit ) Label Philadelphia International Records Songwriter ( s ) Kenny Gamble Leon Huff Producer (
s ) Kenny Gamble Leon Huff Lou Rawls singles chronology `` A Natural Man '' ( 1971 ) `` You 'll Never Find Another Love Like Mine '' ( 1976 ) `` Groovy People
'' ( 1976 ) `` A Natural Man '' ( 1971 ) `` You 'll Never Find Another Love Like Mine '' ( 1976 ) `` Groovy People '' ( 1976 ) `` You 'll Never Find Another
Love Like Mine '' ( written by Kenny Gamble & Leon Huff ) is a song performed by R&B singer Lou Rawls on his 1976 album All Things in Time .
</item 3>

<item 4>
Now That I've Found You: A Collection
Atlanta '' ( Mick Ralphs ) -- 4 : 41 ( Previously Unreleased ) `` Broadway '' ( Sidney & Suzanne Cox ) -- 3 : 57 ( Previously Unreleased ) `` Every Time You Say
Goodbye '' ( John Pennell ) -- 3 : 13 ( From the Album `` Every Time You Say Goodbye '' by Alison Krauss & Union Station ) `` Tonight I 'll Be Lonely Too '' (
Sidney Cox ) -- 3 : 25 ( From the Album `` I 've Got That Old Feeling '' by Alison Krauss ) `` Teardrops Will Kiss the Morning Dew '' ( Paul Craft ) -- 3 : 38 (
From the Album `` Two Highways '' by Alison Krauss & Union Station ) `` Sleep On '' ( Nelson Mandrell ) -- 2 : 23 ( From the Album `` Too Late to Cry '' by
Alison Krauss ) `` When God Dips His Pen of Love in My Heart '' ( Cleavant Derricks ) -- 2 : 26 ( From the Album `` Everybody 's Reaching Out for Someone '' by
The Cox Family ) `` I Will '' ( John Lennon ,
</item 4>

<item 5>
You'll Never Find Another Love Like Mine
You 've Heard It All Let Me Be Good to You Sit Down and Talk to Me Singles `` Love Is a Hurtin ' Thing '' `` Your Good Thing ( Is About to End ) '' `` Bring It
On Home to Me '' `` You 'll Never Find Another Love Like Mine '' `` Lady Love '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=You%27ll_Never_Find_Another_Love_Like_Mine&oldid=803225603 '' Categories : 1976 singles 1976 songs Billboard Adult
Contemporary number - one singles Billboard Hot R&B / Hip - Hop Songs number - one singles Lou Rawls songs Philadelphia International Records singles Songs
written by Kenny Gamble Songs written by Leon Huff Songs from animated films Hidden categories : All articles with dead external links Articles with dead
external links from July 2016 Articles with permanently dead external links Articles with hAudio microformats Talk Contents About Wikipedia Italiano Português
Edit links This page was last edited on 1 October 2017 , at 07 : 04 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply .
</item 5>

<item 6>
You'll Never Find Another Love Like Mine
Cover versions ( edit ) `` You 'll Never Find Another Love Like Mine '' has been covered by singers Michael Bublé , Laura Pausini , reggae singer John Holt and
by the Dub Pistols ( who use a sample of John Holt 's version ) on their Speakers and Tweeters album . Jazz saxophonist Stanley Turrentine covered the song on
his 1976 album The Man with the Sad Face . as did Hank Crawford on Hank Crawford 's Back . This song was also featured on The Proud Family Soundtrack . See also
( edit ) List of number - one R&B singles of 1976 ( U.S. ) List of number - one adult contemporary singles of 1976 ( U.S. ) References ( edit ) Jump up ^
Whitburn , Joel ( 2004 ) . Top R&B / Hip - Hop Singles : 1942 - 2004 . Record Research . p. 483 . Jump up ^ Whitburn , Joel ( 2004 ) . Hot Dance / Disco : 1974
- 2003 . Record Research . p. 213 .
</item 6>

<item 7>
You'll Never Find Another Love Like Mine
in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy , That ' 70s Show ( 1998 -- 2006 ) , South Park ( 1997 -- ) , Two and a Half Men ( 2003
-- 2015 ) , and Psych ( 2006 -- 2014 ) . The song could also be heard in an episode of The Proud Family , where Lou Rawls sings and dances with Penny Proud . In
addition , it was performed by the singer in doll form in an Action League Now ! segment on KaBlam ! . The song `` If You Could Love Me '' by Edwyn Collins uses
many of the same chords , and has a similar sound . Rocco DiSpirito and Karina Smirnoff also danced the rumba to this song in week 2 of season 7 of Dancing with
the Stars .
</item 7>

<item 8>
You'll Never Find Another Love Like Mine
The song proved to be Rawls ' breakthrough hit , reaching number one on both the R&B and Easy Listening charts as well as number four on the dance chart and
number two on the US Billboard Hot 100 , where it was kept from the top spot for two weeks by `` You Should Be Dancing '' by The Bee Gees and `` ( Shake , Shake
, Shake ) Shake Your Booty '' by KC and the Sunshine Band , respectively . This was the first and only time that one of Rawls ' records managed to reach
Billboard 's pop top ten . It was the first big hit for Philadelphia International to feature the reformulated MFSB , after many of the original members left
Gamble and Huff for better opportunities . The song started Rawls ' live shows from 1977 on . The single went on to sell over a million copies and was certified
gold by the RIAA . Contents ( hide ) 1 Chart performance 1.1 Weekly charts 1.
</item 8>

<item 9>
You'll Never Find Another Love Like Mine
Contents ( hide ) 1 Chart performance 1.1 Weekly charts 1.2 Year - end charts 2 Later uses 3 Cover versions 4 See also 5 References 6 External links Chart
performance ( edit ) Weekly charts ( edit ) Chart ( 1976 -- 77 ) Peak position Australia KMR 22 Canada RPM Top Singles UK 10 US Billboard Hot 100 US Billboard
Hot Dance Club Play US Billboard Hot Adult Contemporary Tracks US Billboard Hot Black Singles Year - end charts ( edit ) Chart ( 1976 ) Rank Canada 38 US
Billboard Hot 100 32 Chart ( 1977 ) Rank Australia 97 Later uses ( edit ) It can also be heard in the films The Hot Chick ( 2002 ) , Guess Who ( 2005 ) ,
Disturbia ( 2007 ) , Ice Age : Dawn of the Dinosaurs ( 2009 ) , Hit and Run ( 2012 ) , Veronica Mars ( 2014 ) , and on the TV sitcoms My Wife and Kids ( 2001 --
2005 ) , in which Lou Rawls himself sings it to Damon Wayans during a colonoscopy ,
</item 9>

<item 10>
You'll Never Find Another Love Like Mine
Top Adult Contemporary : 1961 - 2001 . Record Research . p. 200 . Jump up ^ `` Top Singles -- Volume 26 , No. 14 & 15 , January 08 1977 '' . RPM . Library and
Archives Canada . Retrieved June 13 , 2016 . Jump up ^ `` Top 100 Hits of 1976 / Top 100 Songs of 1976 '' . Musicoutfitters.com . Retrieved 2016 - 10 - 12 .
Jump up ^ Erlewine , Michael . The Man with the Sad Face -- Review at AllMusic . Retrieved April 16 , 2015 . External links ( edit ) Lyrics of this song at
MetroLyrics ( hide ) Lou Rawls Albums Stormy Monday All Things in Time Unmistakably Lou When You Hear Lou ,
</item 10>
=== END ITEM id=d024857c19669436 ===

=== ITEM id=51b153927d0bea13 ===
Gold sentences and facts:
Sentence 0: Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.
  Fact 0.0: Tender Fictions is a 1996 autobiographical documentary film.
  Fact 0.1: Tender Fictions was directed by American experimental filmmaker Barbara Hammer.
Sentence 1: Bougainville – Our Island Our Fight is a 1998 Australian documentary film.
  Fact 1.0: Bougainville – Our Island Our Fight is a 1998 Australian documentary film.
Sentence 2:  It was produced and directed by Wayne Coles-Janess.
  Fact 2.0: Bougainville – Our Island Our Fight was produced by Wayne Coles-Janess.
  Fact 2.1: Bougainville – Our Island Our Fight was directed by Wayne Coles-Janess.

Retrieved items:
<item 1>
Richard Pleasance
Richard Arnold Pleasance is an Australian rock musician and producer.

 He was a founding member of Boom Crash Opera on guitar, bass guitar, vocals and as a songwriter in 1985; they released three albums before Pleasance left in
1992.

 Their hit Australian Recording Industry Association (ARIA) singles, "Great Wall" (No. 5, 1986) and "Onion Skin" (No. 11, 1989) were co-written by Pleasance,
who also co-produced their second album, "These Here Are Crazy Times" (No. 10, 1989).

 His debut solo release, "Galleon" received four nominations at the ARIA Music Awards for 1992.

 Pleasance composed the theme music for Australian television series, "SeaChange" (1998–2001), for 2006 feature film "Kenny" and more recently he composed the
theme music for the prison drama series "Wentworth".

 Pleasance is married to Michelle and, as from May 2009, he was living in Hepburn Springs, Victoria where he has a recording studio.
</item 1>

<item 2>
The Ipcress File (film)
The Ipcress File is a 1965 British espionage film directed by Sidney J. Furie, starring Michael Caine and featuring Guy Doleman and Nigel Green.

 The screenplay by Bill Canaway and James Doran was based on Len Deighton's novel, "The IPCRESS File" (1962).

 It has won critical acclaim and a BAFTA award for best British film.

 In 1999 it was included at number 59 on the BFI list of the 100 best British films of the 20th century.
</item 2>

<item 3>
Wayne Coles-Janess
Wayne Coles-Janess is an Australian producer, writer and director of drama and documentary film and TV programs.

 Based in Melbourne, Australia, he has produced documentaries about frontier places in the country.

 He has also made some documentaries in several international locations, including during times of war.
</item 3>

<item 4>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 4>

<item 5>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 5>

<item 6>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 6>

<item 7>
Waiting for Happiness
Waiting for Happiness (original title: Heremakono) is a 2002 drama film written and directed by Abderrahmane Sissako.

 Main characters are a student, who has returned to his home in Nouadhibou, an electrician and his child apprentice, and the local women.

 The film is characterized by a succession of scenes of the daily life of the characters which are unique to their particular African and Arab cultures, while
borrowing from tropes of Tayeb Saleh's Season of Migration to the North (موسم الهجرة إلى الشمال).

 The viewer must interpret the scenes without much help from narrator or plot, while the structure of the film hangs on a series of mundane but visually
arresting moments, many of which are repeated in other works in Abderrahmane Sissako's opus, including scenes at a barber shop and a photo booth, also present
in his earlier La Vie Sur Terre and later Timbuktu.
</item 7>

<item 8>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 8>

<item 9>
Beyond This Place (2010 film)
Beyond This Place (2010) is a documentary film directed by Kaleo La Belle, screened at a number of film festivals.

 In it, La Belle reunites with his biological father Cloud Rock La Belle, a charismatic figure who was largely absent from his life.

 The film deals, in a personal and intimate way, with issues of parenting, issues of freedom versus responsibility, and with the aging of the 60's generation.
</item 9>

<item 10>
Flight of the Red Balloon
Flight of the Red Balloon (French: Le voyage du ballon rouge ) is a 2007 French-Taiwanese film directed by Hou Hsiao-hsien.

 It is the first part in a new series of films produced by Musée d'Orsay, and tells the story of a French family as seen through the eyes of a Chinese student.

 The film was shot in August and September 2006 on location in Paris.

 This is Hou Hsiao-hsien's first non-Asian film.

 It references the classic 1956 French short "The Red Balloon" directed by Albert Lamorisse.
</item 10>

<item 11>
The Boys in Company C
The Boys in Company C, directed by Sidney J. Furie, starring Stan Shaw, Andrew Stevens, Craig Wasson, James Canning, and Michael Lembeck, is a 1978 film about
United States Marine Corps recruits preparing for duty, and their subsequent combat in the Vietnam War.

 It was among the first Vietnam War films to appear after the Vietnam Era, and was also the first role for R. Lee Ermey of "Full Metal Jacket" fame.

 "The Boys in Company C" is the first in Furie's Vietnam War motion picture trilogy, followed by 2001's "Under Heavy Fire" and 2006's "The Veteran".
</item 11>

<item 12>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 12>

<item 13>
Bougainville – Our Island Our Fight
Bougainville – Our Island Our Fight is a 1998 Australian documentary film.

 It was produced and directed by Wayne Coles-Janess.
</item 13>

<item 14>
The Colleen Bawn
The Colleen Bawn, or The Brides of Garryowen is a melodramatic play written by Irish playwright Dion Boucicault.

 It was first performed at Miss Laura Keene's Theatre, New York, on 27 March 1860 with Laura Keene playing Anne Chute and Boucicault playing Myles na Coppaleen.

 It was most recently performed in Dublin at the Project Arts Centre in July and August 2010.

 Several film versions have also been made.
</item 14>

<item 15>
Life at the End of the Rainbow
Life at the End of the Rainbow is a 2002 documentary by Australian filmmaker Wayne Coles-Janess about the small farming community of Rainbow, population 500,
which lies on the edge of the Big Desert, North Western Victoria, Australia.

 It is 55 minutes long.
</item 15>

<item 16>
Tender Loving Care (video game)
Tender Loving Care is an interactive movie originally released in 1998 by Aftermath Media.

 It is a psychological thriller starring Michael Esposito, Beth Tegarden, and John Hurt as Dr. Turner.

 It was written and directed by David Wheeler and produced by Rob Landeros, who also designed the interactive features.

 The game was originally produced with the intention of releasing the game under the Trilobyte label, but Landeros was fired from the company before it was
released.

 "Tender Loving Care" was later released under Landeros's new company, Aftermath Media, on CD-ROM, with the option for users to watch the movie as a
feature-length film as opposed to interacting with the game.

 In October 2012 the game was re-released under the Trilobyte Games label on the Apple iOS platform.

 the game is based on the 1984 novel of the same name by Andrew Neiderman
</item 16>

<item 17>
Waiting for Happiness
The film presents typical Mauritanian moments of beauty, struggle, alienation, and humor, which are experienced by groups socially divided from each other, such
as Bidhan women drinking tea and gossiping, West African migrants passing through Mauritania to get to Europe (and finding an unsuccessful comrade washed
ashore).

 The young protagonist who has returned interacts with all of these groups as an outsider, as he struggles to remember even his own Hassaniya Arabic dialect,
but prefers instead French.

 Many of the themes and characters presage Sissako's 2014 film Timbuktu, and both explore liminal Sahel identities authentically situated in everyday life.

 Waiting for Happiness premiered at the 2002 Cannes Film Festival in the Un Certain Regard section.
</item 17>

<item 18>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 18>

<item 19>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 19>

<item 20>
The Coconut Revolution
The Coconut Revolution is a 2001 multi-award winning documentary film about the struggle of the indigenous peoples of Bougainville Island during the
Bougainville Civil War.

 The movement is described as the "world's first successful eco-revolution" and has drawn parallels with the conflict depicted in the 2009 film, "Avatar".
</item 20>
=== END ITEM id=51b153927d0bea13 ===
