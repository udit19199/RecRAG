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

=== ITEM id=6246b65d6a9ad7ea ===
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
Queen (band)
In September 2010, Brian May announced in a BBC interview that Sacha Baron Cohen was to play Mercury in a film of the same name. Time commented with approval on
his singing ability and visual similarity to Mercury. However, in July 2013, Baron Cohen dropped out of the role due to "creative differences" between him and
the surviving band members. In December 2013, it was announced that Ben Whishaw, best known for playing Q in the James Bond film Skyfall, had been chosen to
replace Cohen in the role of Mercury. The motion picture is being written by Peter Morgan, who had been nominated for Oscars for his screenplays The Queen and
Frost/Nixon. The film, which is being co-produced by Robert De Niro's TriBeCa Productions, will focus on Queen's formative years and the period leading up to
the celebrated performance at the 1985 Live Aid concert.
</item 1>

<item 2>
Charlie and the Chocolate Factory
One day, Charlie sees a fifty - pence coin (dollar bill in the US version) buried in the snow. He then buys himself a Wonka Bar and finds the fifth golden
ticket and shows it to his parents. The ticket says he can bring any family members with him to the factory and Charlie's parents decide to allow Grandpa Joe to
go with him.
</item 2>

<item 3>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 3>

<item 4>
Digory Kirke
In the 2005 film The Chronicles of Narnia: The Lion, the Witch and the Wardrobe, he is played as an adult by Jim Broadbent.
</item 4>

<item 5>
Charlie and the Chocolate Factory (soundtrack)
Charlie and the Chocolate Factory: Original Motion Picture Soundtrack is the soundtrack to Tim Burton's 2005 film of the same name. The film's music was
composed by Danny Elfman who also provided vocals for the songs.
</item 5>

<item 6>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 6>

<item 7>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and, along with four other contest winners, is led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 7>

<item 8>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada
</item 8>

<item 9>
Julie Dawn Cole
Julie Dawn Cole (born 26 October 1957) is an English actress who has been active for some 40 years. She began as a child performer in what remains her best -
remembered film, 1971's Willy Wonka & the Chocolate Factory, playing the spoiled Veruca Salt. She has two children.
</item 9>

<item 10>
David Copperfield (illusionist)
Copperfield also played the character The Magician in the 1980s horror film Terror Train and had an uncredited appearance in the 1994 film Prêt - à - Porter.
Most of his media appearances have been through television specials and guest spots on television programs. His illusions have included the disappearance of a
Learjet (1981), the vanishing and reappearance of the Statue of Liberty (1983), levitating over the Grand Canyon (1984), walking through the Great Wall of China
(1986), escaping from Alcatraz prison (1987), the disappearance of an Orient Express dining car (1991) and flying on stage for several minutes (1992).
</item 10>

<item 11>
Elijah Wood
Elijah Jordan Wood (born January 28, 1981) is an American actor, voice actor, DJ, and producer. He is best known for his high - profile leading role as Frodo
Baggins in Peter Jackson's epic film trilogy The Lord of the Rings (2001 -- 03).
</item 11>

<item 12>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 12>

<item 13>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory Theatrical release poster Directed by Tim Burton Produced by Brad Grey Richard D. Zanuck Screenplay by John August Based on
Charlie and the Chocolate Factory by Roald Dahl Starring Johnny Depp Freddie Highmore David Kelly Helena Bonham Carter Noah Taylor Missi Pyle James Fox Deep Roy
Christopher Lee Narrated by Geoffrey Holder Music by Danny Elfman Cinematography Philippe Rousselot Edited by Chris Lebenzon Production companies The Zanuck
Company Plan B Entertainment Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date July 10, 2005 (2005 - 07 - 10) (Grauman's Chinese
Theatre) July 15, 2005 (2005 - 07 - 15) (United States) July 29, 2005 (2005 - 07 - 29) (United Kingdom) Running time 115 minutes Country United States United
Kingdom Language English Budget $150 million Box office $475 million
</item 13>

<item 14>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 14>

<item 15>
A Dog's Purpose (film)
His strong spirit is reborn and reincarnated as a newborn Retriever puppy in 1961. Toby leaves his cage at a puppy mill and is found by two garbage men who plan
to sell him for their own profit. They leave to drink and Toby is spotted locked inside their pick - up truck by a young boy named Ethan and his mother, who
rescue him from the brink of death by heatstroke. After they convince Ethan's father, the dog is allowed to stay and renamed Bailey.
</item 15>

<item 16>
Oz the Great and Powerful
Oz the Great and Powerful is a 2013 American fantasy adventure film directed by Sam Raimi and produced by Joe Roth, from a screenplay written by David Lindsay -
Abaire and Mitchell Kapner. The film stars James Franco, Michelle Williams, Rachel Weisz and Mila Kunis, with Zach Braff, Bill Cobbs, Joey King, and Tony Cox in
supporting roles. Based on L. Frank Baum's Oz novels and set 20 years before the events of the original novel, Oz the Great and Powerful is a spiritual prequel
to the 1939 Metro - Goldwyn - Mayer film, The Wizard of Oz. The film tells the story of Oscar Diggs, a deceptive magician who arrives in the Land of Oz and
encounters three witches: Theodora, Evanora, and Glinda. Oscar is then enlisted to restore order in Oz, while struggling to resolve conflicts with the witches
and himself.
</item 16>

<item 17>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 17>

<item 18>
Nanny McPhee and the Big Bang
Maggie Smith as Agatha Rose Doherty (née Brown), the owner of the shop at which Mrs. Green works. She is baby Aggie from the first film grown up.
</item 18>

<item 19>
The Cracker Factory
The Cracker Factory is an American television movie directed by Burt Brinckerhoff. The teleplay by Richard Shapiro is based on the best-selling 1977 novel by
Joyce Rebeta-Burditt. The film was broadcast by ABC on March 16, 1979.
</item 19>

<item 20>
Vladimír Čech
In 1977 Vladimír Čech graduated from the Theatre Faculty of the Academy of Performing Arts acting field and then played in Petr Bezruč Theatre in Ostrava, the
Silesian Theatre in Opava, Ostrava State Theatre, the Český Těšín Theatre, Oldřich Stibor State Theatre in Olomouc (today Moravian Theatre) and in the East
Bohemia Theatre in Pardubice. From 1990 to 1992 he worked as a member of the Czech National Council. Since 1999 he was a freelance actor, a member of File City
theatres in Prague. He was also a host of the Czech version of Who Wants to Be a Millionaire? called Chcete být milionářem?, where he worked until September
2003. In 2008, Česká televize made a documentary series "Na vrcholky hor s Vladimírem Čechem" with Vladimír Čech as the main character. On ČT he was the
moderator of the program "Barvy života".
</item 20>

<item 21>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 21>

<item 22>
Charlie Quirke
Charlie Quirke is a British actor, best known for playing Travis Stubbs in the ITV sitcom Birds of a Feather.
</item 22>

<item 23>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 23>

<item 24>
Jack P. Shepherd
Jack P. Shepherd Jack Peter Shepherd (1988 - 01 - 14) 14 January 1988 (age 30) Occupation Actor Years active 1999 -- present Employer ITV Known for Role of
David Platt Notable work David Platt in Coronation Street Height 5 ft 6 in (1.68 m) Television Coronation Street (2000 --) Children
</item 24>

<item 25>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 25>

<item 26>
Secret of the Wings
Jeff Bennett as Clank, a large tinker fairy. Jane Horrocks as Fairy Mary, the oversee of all tinker fairies. Jodi Benson as Healing Fairy. Kari Wahlgren as
Receptionist. Thomas Lennon as Reading Fairy. Ben Diskin as Slush, a Glacier Fairy. Jesse McCartney as Terence, a dust fairy. Jeff Bennett as Fairy Gary, the
oversee of all dust fairy. Kathy Najimy as The Minister of Summer. John DiMaggio as The Minister of Autumn. Steve Valentine as The Minister of Spring. Dee
Bradley Baker as Cheese / Fiona / Blaze. Anjelica Huston as Queen Clarion, the queen of all Pixie Hollow and Lord Milori's love interest.
</item 26>

<item 27>
Patrick Stewart
In the 1980s, Stewart began working in American television and film, with roles such as Captain Jean - Luc Picard in Star Trek: The Next Generation and its
successor films, as Professor Charles Xavier in the X-Men series of superhero movies, the lead of the Starz TV series Blunt Talk, and voice roles such as CIA
Deputy Director Avery Bullock in American Dad! and the poo emoji in The Emoji Movie. Having remained with the Royal Shakespeare Company, in 2008 Stewart played
King Claudius in Hamlet on the West End and won a second Olivier Award.
</item 27>

<item 28>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Anglo - Indian actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 28>

<item 29>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 29>

<item 30>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Kenyan - English actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 30>

<item 31>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 31>

<item 32>
Chocolate Factory
Chocolate Factory is the fifth solo album by American recording artist R. Kelly, released on February 18, 2003 by Jive Records. Recording sessions took place
mainly at Rockland Studios and Chicago Recording Company in Chicago, Illinois, and the album was primarily written, arranged, and produced by R. Kelly.
"Chocolate Factory" was conceived by Kelly amid controversy over his sex scandal at the time.
</item 32>

<item 33>
List of Charlie and the Chocolate Factory characters
Charlie Bucket is a title character and the protagonist of Charlie and the Chocolate Factory, its sequel Charlie and the Great Glass Elevator, and the film
adaptations of these books. He is depicted as a kind - hearted, nice, selfless, sweet, brave, but poor boy that lives with his mother, father and four bedridden
grandparents. Charlie was to have been a little black boy at the outset, but the detail was changed at the insistence of Dahl's literary agent to better appeal
to audiences. In 1971, he has a newspaper route after school. He and his family follow the progress of the hunt for the Golden Tickets in newspapers, in films,
and on television. Unlike the first four finalists, Charlie is honest and generous. In the 1971 film, Charlie was portrayed by Peter Ostrum, in his only film
appearance. His nationality is never explicitly stated, but in the 1971 film, he speaks with an American accent, and in the 2005 film, he speaks with an English
accent. The filmmakers have stated that it was their intention that Charlie's hometown be kept ambiguous.
</item 33>

<item 34>
List of Charlie and the Chocolate Factory characters
Violet Beauregarde Charlie and the Chocolate Factory character First appearance Charlie and the Chocolate Factory Created by Roald Dahl Portrayed by Denise
Nickerson (1971) AnnaSophia Robb (2005) Voiced by AnnaSophia Robb (2005 video game) Dallas Lovato (Tom and Jerry: Willy Wonka and the Chocolate Factory)
Information Gender Female Family Ginger Beauregarde (mother) Sam Beauregarde (father) Nationality American
</item 34>

<item 35>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 35>

<item 36>
Peter Ostrum
Peter Gardner Ostrum (/ ˈpiːtər ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in
the 1971 motion picture Willy Wonka & the Chocolate Factory.
</item 36>

<item 37>
John Bell (Scottish actor)
John Bell (born October 20, 1997) is a Scottish actor who played Bain in two installments of the Hobbit film series, Angus in Battleship, Helius in Wrath of the
Titans and as Toby Coleman in Tracy Beaker Returns.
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
The Road to El Dorado
The Road to El Dorado is a 2000 American animated adventure musical fantasy comedy film produced by DreamWorks Animation. It was directed by Eric ``Bibo
''Bergeron and Don Paul; Will Finn and David Silverman directed additional sequences. The film stars Kevin Kline, Kenneth Branagh, Armand Assante, Jim Cummings,
Edward James Olmos, Tobin Bell and Rosie Perez. The soundtrack features songs by Elton John and Tim Rice (the Oscar winning songwriting team of Disney's The
Lion King), as well as composers Hans Zimmer and John Powell.
</item 39>

<item 40>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 40>

<item 41>
Gary Oldman
He also played a lead role in Catherine Hardwicke's Red Riding Hood. Oldman voiced the role of villain Lord Shen and was nominated for an Annie Award for his
performance in Kung Fu Panda 2.
</item 41>

<item 42>
Freaky Friday (2003 film)
Anna Coleman is an average teenager with a stressful life due to her stodgy widowed mother, Tess, and annoying younger brother, Harry. The conflicts revolve
around: Tess's upcoming second marriage to Ryan, which Anna is not emotionally ready for due to her father's death three years before; Anna's pop rock band -
Pink Slip - which Tess hates because according to Anna, she thinks that they are all noise; Anna's claims about her archrival, Stacey Hinkhouse, who does n't
stop tormenting her and has Tess convinced that she and Anna are still best friends like they used to be; and her sadistic English teacher, Mr. Elton Bates, who
gives her an ``F ''on everything she does no matter how hard she tries. Tess also disapproves of Anna's crush, Jake, an older student. To make matters worse,
Anna gets detention twice during the school day. One for backtalking to Mr. Bates in the hallway, and another for hitting Stacey in the back with a volleyball
on purpose during physical education after Stacey did it multiple times to her on purpose and got away scot free.
</item 42>

<item 43>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 43>

<item 44>
Daniel Goddard (actor)
Daniel Richard Goddard (born 28 August 1971) is an Australian model and actor. He is known for his starring role as Dar on the syndicated action drama
BeastMaster, based on the 1982 film The Beastmaster, and for playing Cane Ashby on the CBS daytime soap opera The Young and the Restless since 2007.
</item 44>

<item 45>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 45>

<item 46>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 46>

<item 47>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 47>

<item 48>
Lost in Space (film)
William Hurt as Professor John Robinson Mimi Rogers as Professor Maureen Robinson Heather Graham as Dr. Judy Robinson Lacey Chabert as Penny Robinson Jack
Johnson as Will Robinson Matt LeBlanc as Major Don West Gary Oldman as Dr. Zachary Smith / Spider Smith Dick Tufeld as the voice of the Robot Jared Harris as
Older Will Robinson Lennie James as Jeb Walker
</item 48>

<item 49>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 49>

<item 50>
Freddie Stroma
Frederic Wilhelm C.J. Sjöström (born 8 January 1987), known professionally as Freddie Stroma, is a British actor and model, best known for playing Cormac
McLaggen in the Harry Potter film series and Luke in the 2011 musical comedy film A Cinderella Story: Once Upon a Song. He starred as Adam Cromwell on the
dramedy series Unreal, which premiered on Lifetime in June 2015. He starred as Brit Vayner in the 2016 Michael Bay war film, 13 Hours: The Secret Soldiers of
Benghazi. In 2016, he played H.G. Wells in the ABC series, Time After Time.
</item 50>

<item 51>
Theo Carver
The character was created by then head writer Dena Higley and introduced as the newborn son of Salem's mayor Abe Carver and his doctor wife, Lexie Carver. Child
actors, Chase and Tyler Johnson appeared in the role from 2003 to 2004, Kavi Faquir from 2006 to 2007, and Amyrh Harris in 2007. In 2008, child actor Terrell
Ransom, Jr. stepped into the role as the character was diagnosed with autism. Theo's autism diagnosis proved to be the character's most significant storyline as
well as his close friendship with Ciara Brady. Ransom was beloved by fans and critics and also earned two Young Artist Award nominations for his portrayal of
Theo.
</item 51>

<item 52>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 52>

<item 53>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 53>

<item 54>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 54>

<item 55>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 55>

<item 56>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory is a 1971 American musical fantasy family film directed by Mel Stuart, and starring Gene Wilder as Willy Wonka. It is an
adaptation of the 1964 novel Charlie and the Chocolate Factory by Roald Dahl. Dahl was credited with writing the film's screenplay; however, David Seltzer, who
went uncredited in the film, was brought in to re-work the screenplay against Dahl's wishes, making major changes to the ending and adding musical numbers.
These changes and other decisions made by the director led Dahl to disown the film.
</item 56>

<item 57>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 57>

<item 58>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 58>

<item 59>
Chocolate with Nuts
``Chocolate with Nuts ''is the 12th episode in the third season, and the 52nd overall episode of American animated television series SpongeBob SquarePants. It
is written by the storyboard directors, Paul Tibbitt and Kaz, alongside Kent Osborne and Merriwether Williams, with Andrew Overtoom serving as animation
director. It was produced in 2001 and aired on Nickelodeon in the United States on June 1, 2002. In this episode, SpongeBob and Patrick become entrepreneurs in
an attempt to live the fancy life.
</item 59>

<item 60>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 60>

<item 61>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 61>

<item 62>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 62>

<item 63>
Cheaper by the Dozen (2003 film)
But the kids cause trouble at school. Kate hears from the kids about the chaos and comes home to deal with it. Diane decides to create another promotion by
inviting Oprah to tape a segment about the Bakers in their home. Despite coaching from Kate, the Bakers do n't show the family Kate described in her book. With
Mark all agitated due to his frog's death, an altercation occurs before the segment starts, causing it's cancellation. Mark flees from home. Tom finds Mark on a
train. The Baker family reunites, address their issues with each other, & Tom quits his job.
</item 63>

<item 64>
Buzz Lightyear
Tim Allen voiced the character in the Toy Story film series and the Buzz Lightyear movie, while Patrick Warburton provided Buzz's voice for the TV series, and
Pat Fraley voiced him for the video games and the attractions in Disney Parks.
</item 64>

<item 65>
List of Charlie and the Chocolate Factory characters
Veruca Salt is a greedy, demanding, manipulative and stingy brat. She demands every single thing she wants (and more), the second person to find a Golden
Ticket, the third eliminated from the tour. A selfish, rotten brat who shows her wealthy family no mercy and has absolutely no regard for other people's
property, Veruca frequently pesters her parents to purchase a variety of different objects for her. In the 2005 film, it is revealed that she owns a pony, two
dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster, totalling up to 21 pets. But when she interferes with the
trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars, she is judged as a ``bad nut ''by the squirrels and discarded into
the adjacent 'garbage chute' and her parents follow. All three are later seen leaving the factory`` covered in garbage''. Her nationality was never specified in
Dahl's novel, but she hails from an upper - class family in the United Kingdom in both films.
</item 65>

<item 66>
The Boss Baby
The Boss Baby is a 2017 American computer - animated comedy film loosely based on the 2010 picture book of the same name by Marla Frazee and produced by
DreamWorks Animation. Directed by Tom McGrath and written by Michael McCullers, the film stars the voices of Alec Baldwin as the title character, along with
Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war for adults' love between
babies and puppies.
</item 66>

<item 67>
White Queen (Through the Looking-Glass)
White Queen Alice character Alice and the White Queen. Art by John Tenniel (1865) First appearance Through the Looking - Glass Created by Lewis Carroll
Portrayed by Anne Hathaway (Alice in Wonderland, Alice Through the Looking Glass) Emma Rigby (Once Upon a Time in Wonderland) Information Species Human Gender
Female Occupation Queen Spouse (s) White King Children Lily (a pawn) Nationality Looking - Glass Land
</item 67>

<item 68>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 68>

<item 69>
Fred Gwynne
Fred Gwynne's performance as Jud Crandall in Pet Sematary was based on author Stephen King himself, who is only an inch shorter than the actor, and uses a
similarly thick Maine dialect. Gwynne also had roles in the movies Simon, On the Waterfront, So Fine, Disorganized Crime, The Cotton Club, Captains Courageous,
The Secret of My Success, Water, Ironweed, Fatal Attraction and The Boy Who Could Fly. Despite his misgiving about having been typecast, he also agreed to
reprise the role of Herman Munster for the 1981 TV reunion movie The Munsters' Revenge. Gwynne played Judge Chamberlain Haller in his last film, the 1992 comedy
My Cousin Vinny. As a Yale Law School - educated judge in the film, he used a Southern accent in his verbal sparring with Joe Pesci's character, Vincent ``Vinny
''Gambini.
</item 69>

<item 70>
Jareb Dauplaise
Jareb Dauplaise (born March 18, 1979) is an American actor. He played Wayne in "The Suite Life of Zack & Cody". He has also appeared in a commercial for the
restaurant El Pollo Loco. Dauplaise stars in the film "The Prankster", playing Blotto.
</item 70>

<item 71>
Alice in Wonderland (2010 film)
Helena Bonham Carter as The Red Queen. She is an amalgamation of two Carroll characters: the Red Queen and the Queen of Hearts. Her first name is a play on the
word irascible because she is easily irritated, obstreperous, impatient, and quick to anger. Bonham Carter's head was digitally increased to three times its
original size on screen. The character hates animals, and chooses to use them as servants and furniture. It is implied that the Red Queen beheaded her former
husband, the King. The actress took inspiration from her young daughter Nell, a toddler, stating that, ``The Red Queen is just like a toddler, because she's got
a big head and she's a tyrant. ''
</item 71>

<item 72>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
</item 72>

<item 73>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 73>

<item 74>
Grown Ups (film)
In 1978, five childhood friends win their junior high school basketball championship. Afterwards, they celebrate at a rented lake house. The friends' coach,
whom they nickname ``Buzzer ''(Blake Clark), encourages them to live their lives in a similar way to how they played the game. Thirty years later, Lenny (Adam
Sandler) has become an ambitious Hollywood talent agent with his wife, fashion designer Roxanne (Salma Hayek), and his three children -- daughter Becky (Alexys
Nicole Sanchez) and two sons Greg (Jake Goldberg) and Keith (Cameron Boyce). The boys act very spoiled in his vicinity, much to his annoyance. Eric (Kevin
James) claims he is now a co-owner of a lawn furniture company, but is disappointed in his wife Sally (Maria Bello) for continuing to breastfeed Bean (Morgan
Gingerich), one of his two children, the other being Donna (Ada - Nicole Sanger). Kurt (Chris Rock) is a stay - at - home father with two children, Andre and
Charlotte (Nadji Jeter and China Anne McClain).
</item 74>

<item 75>
There Will Be Blood
There Will Be Blood is a 2007 American drama film written and directed by Paul Thomas Anderson. It stars Daniel Day - Lewis and Paul Dano. The film was inspired
by Upton Sinclair's novel Oil! It tells the story of a silver miner - turned - oilman (Day - Lewis) on a ruthless quest for wealth during Southern California's
oil boom of the late 19th and early 20th centuries. Kevin J. O'Connor, Ciarán Hinds, and Dillon Freasier are also featured in the film.
</item 75>

<item 76>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 76>

<item 77>
A Series of Unfortunate Events (TV series)
Presley Smith as Sunny Baudelaire, the infant child of the Baudelaires with unnaturally strong teeth. Tara Strong provides Sunny's babbling sound effects, the
meaning of which is often translated in subtitles.
</item 77>

<item 78>
Jason Keng-Kwin Chan
Born in Kuala Lumpur, Malaysia, Chan is of Chinese descent and moved to Perth, Australia with his family when he was only 5 years old. He entered medical school
at the University of Western Australia, but Chan continued to pursue the creative arts, studying ballet, contemporary dance, and jazz dance at the Western
Australian Academy of Performing Arts. After graduating, he obtained his Fellowship in General Practice and worked as a General Practitioner for a few years
before gaining a place in the renowned National Institute of Dramatic Art (NIDA) in Sydney (other graduates include: Mel Gibson, Cate Blanchett, Judy Davis, Baz
Luhrmann and Hugo Weaving) where he obtained a Bachelor of Dramatic Arts in Acting. He is the co-founder of the Production Company "BananaMana Films" along with
Christian Lee. Chan currently resides in Singapore.
</item 78>

<item 79>
Peter Ostrum
Peter Gardner Ostrum (/ ˈoʊstrəm /; born November 1957) is an American veterinarian and former child actor whose only film role was as Charlie Bucket in the
1971 motion picture Willy Wonka & the Chocolate Factory.
</item 79>

<item 80>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 80>

<item 81>
The Wiz (film)
Diana Ross as Dorothy Michael Jackson as Scarecrow Nipsey Russell as Tin Man Ted Ross as Cowardly Lion Richard Pryor as Herman Smith / The Wiz Lena Horne as
Glinda the Good Witch of the South Mabel King as Evillene / The Wicked Witch of the West Thelma Carpenter as Freida Winzer / Miss One Theresa Merritt as Shelby
Gale / Aunt Em Stanley Greene as Uncle Henry Clinton Jackson as Green Footman # 1 Johnny Brown as Aunt Em's Party
</item 81>

<item 82>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 82>

<item 83>
Daniel Goddard (actor)
Daniel Richard Goddard (born 28 August 1971) is an Australian model and an actor. He is known for his starring role as Dar on the syndicated action drama
BeastMaster, based on the 1982 film The Beastmaster, and for playing Cane Ashby on the CBS daytime soap opera The Young and the Restless since 2007.
</item 83>

<item 84>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 84>

<item 85>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 85>

<item 86>
List of Charlie and the Chocolate Factory characters
The character was played by David Kelly in the 2005 film adaptation, Charlie and the Chocolate Factory. Veteran actor Gregory Peck was originally selected to
play the role, but he died in 2003 before filming began. This version of the character is written as more calm than the 1971 version. An original backstory to
Grandpa Joe's past was added to Tim Burton's film, wherein it is said that Joe worked for Wonka until the latter fired all his workers from his factory due to
constant corporate espionage by rival confectionery manufacturers. When he returns to the factory with Charlie for the tour, Wonka asks if he was a spy working
for a competing factory before he humbly welcomes him back.
</item 86>

<item 87>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 87>

<item 88>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 88>

<item 89>
The Darkest Minds
Amandla Stenberg as Ruby Daly, a teenager with the ability to get into people's minds who escapes from her government camp and finds a group of runaways looking
for East River. Lidya Jewett as Young Ruby Harris Dickinson as Liam Stewart, a kid with telekinesis in the group of runaways. Ruby's love interest. Skylan
Brooks as Chubs, a kid with super intelligence in the group of runaways. Miya Cech as Suzume ``Zu '', a kid with electrokinesis in the group of runaways.
Patrick Gibson as Clancy Gray, the president's son, who, like Ruby, has the power of getting into people's minds. Mandy Moore as Dr. Cate Connor, a doctor and
member of a group fighting against the government Gwendoline Christie as Lady Jane, a bounty hunter of superpowered teens who escape from the camp Golden Brooks
as Molly Daly, Ruby's mother and Paul's wife Wallace Langham as Dr. Viceroy Mark O'Brien as Rob Meadows Bradley Whitford as President Gray, Clancy's father
</item 89>

<item 90>
Dian Bachar
Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey
Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's
"BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes
were cut, he can be seen on the DVD's "Special Features".
</item 90>

<item 91>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 91>

<item 92>
Paddington (film)
Paddington is a 2014 live - action animated comedy film written and directed by Paul King from a story by King and Hamish McColl and produced by David Heyman.
Based on the stories of the character Paddington Bear created by Michael Bond, the film stars Ben Whishaw as the voice of the title character, with Hugh
Bonneville, Sally Hawkins, Julie Walters, Jim Broadbent, Peter Capaldi, and Nicole Kidman in live - action roles. The film tells the story of the eponymous
character Paddington, an anthropomorphic bear who migrates from the jungles of Peru to the streets of London, where he is adopted by the Brown family. Kidman
plays the role of a taxidermist, who attempts to add him to her collection.
</item 92>

<item 93>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 93>

<item 94>
Roy Kinnear
Roy Mitchell Kinnear (8 January 1934 -- 20 September 1988) was an English actor. He is known for his roles in films directed by Richard Lester; including
Algernon in Help! (1965); Clapper in How I Won the War (1967); and Planchet in The Three Musketeers (1973), reprising the latter role in the 1974 and 1989
sequels. He is also known for playing Henry Salt in the 1971 film Willy Wonka & the Chocolate Factory.
</item 94>

<item 95>
The Boss Baby
The Boss Baby is a 2017 American computer - animated adventure comedy film loosely based on the 2010 picture book of the same name written and illustrated by
Marla Frazee and produced by DreamWorks Animation. It was directed by Tom McGrath and written by Michael McCullers, and stars the voices of Alec Baldwin as the
title character, along with Miles Bakshi, Steve Buscemi, Jimmy Kimmel, Lisa Kudrow, and Tobey Maguire. The plot follows a baby who is a secret agent in the war
between babies and puppies.
</item 95>

<item 96>
Celesta
The celesta has been common in cinema for decades. In addition to supplementing numerous soundtrack orchestrations for films of the 1930s, 1940s and 1950s, the
celesta has occasionally been spotlighted to invoke a whimsical air. For example, in Pinocchio (1940), a small motif on the celesta is used whenever the Blue
Fairy appears out of thin air or performs magic. Celesta also provides the signature opening of Pure Imagination, a song (sung by Gene Wilder) from the 1971
film Willy Wonka & the Chocolate Factory. Composer John Williams's scores for the first three Harry Potter films feature the instrument, particularly in the
first two films' frequent statements of ``Hedwig's Theme ''.
</item 96>

<item 97>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 97>

<item 98>
Wil Wheaton
Richard William Wheaton III (born July 29, 1972) is an American actor, blogger, voice actor and writer. He portrayed Wesley Crusher on the television series
Star Trek: The Next Generation, Gordie Lachance in the film Stand by Me, Joey Trotta in Toy Soldiers and Bennett Hoenicker in Flubber. Wheaton has also appeared
in recurring roles as Aqualad in Teen Titans, Cosmic Boy on the Legion of Super Heroes and Mike Morningstar / Darkstar in the Ben 10 universe. He has also
regularly appeared as a fictionalized version of himself on the CBS sitcom The Big Bang Theory and in the roles of Fawkes on The Guild, Colin Mason on Leverage
and Dr. Isaac Parrish on Eureka. Wheaton is also the host and co-creator of the YouTube board game show TableTop.
</item 98>

<item 99>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 99>

<item 100>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and is along with four other contest winners, subsequently led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 100>
=== END ITEM id=6246b65d6a9ad7ea ===
