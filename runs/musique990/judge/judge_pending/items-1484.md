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

=== ITEM id=2c7f95ca7f741522 ===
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
Veruca Salt is a greedy, demanding, manipulative and stingy brat. She demands every single thing she wants (and more), the second person to find a Golden
Ticket, the third eliminated from the tour. A selfish, rotten brat who shows her wealthy family no mercy and has absolutely no regard for other people's
property, Veruca frequently pesters her parents to purchase a variety of different objects for her. In the 2005 film, it is revealed that she owns a pony, two
dogs, four cats, six rabbits, two parakeets, three canaries, a parrot, a turtle, and a hamster, totalling up to 21 pets. But when she interferes with the
trained squirrels used by Willy Wonka to select the best nuts to bake into chocolate bars, she is judged as a ``bad nut ''by the squirrels and discarded into
the adjacent 'garbage chute' and her parents follow. All three are later seen leaving the factory`` covered in garbage''. Her nationality was never specified in
Dahl's novel, but she hails from an upper - class family in the United Kingdom in both films.
</item 1>

<item 2>
List of Charlie and the Chocolate Factory characters
The character was played by David Kelly in the 2005 film adaptation, Charlie and the Chocolate Factory. Veteran actor Gregory Peck was originally selected to
play the role, but he died in 2003 before filming began. This version of the character is written as more calm than the 1971 version. An original backstory to
Grandpa Joe's past was added to Tim Burton's film, wherein it is said that Joe worked for Wonka until the latter fired all his workers from his factory due to
constant corporate espionage by rival confectionery manufacturers. When he returns to the factory with Charlie for the tour, Wonka asks if he was a spy working
for a competing factory before he humbly welcomes him back.
</item 2>

<item 3>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory Theatrical release poster Directed by Tim Burton Produced by Brad Grey Richard D. Zanuck Screenplay by John August Based on
Charlie and the Chocolate Factory by Roald Dahl Starring Johnny Depp Freddie Highmore David Kelly Helena Bonham Carter Noah Taylor Missi Pyle James Fox Deep Roy
Christopher Lee Narrated by Geoffrey Holder Music by Danny Elfman Cinematography Philippe Rousselot Edited by Chris Lebenzon Production companies The Zanuck
Company Plan B Entertainment Village Roadshow Pictures Distributed by Warner Bros. Pictures Release date July 10, 2005 (2005 - 07 - 10) (Grauman's Chinese
Theatre) July 15, 2005 (2005 - 07 - 15) (United States) July 29, 2005 (2005 - 07 - 29) (United Kingdom) Running time 115 minutes Country United States United
Kingdom Language English Budget $150 million Box office $475 million
</item 3>

<item 4>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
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
and is along with four other contest winners, subsequently led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 6>

<item 7>
List of Charlie and the Chocolate Factory characters
Violet Beauregarde Charlie and the Chocolate Factory character First appearance Charlie and the Chocolate Factory Created by Roald Dahl Portrayed by Denise
Nickerson (1971) AnnaSophia Robb (2005) Voiced by AnnaSophia Robb (2005 video game) Dallas Lovato (Tom and Jerry: Willy Wonka and the Chocolate Factory)
Information Gender Female Family Ginger Beauregarde (mother) Sam Beauregarde (father) Nationality American
</item 7>

<item 8>
Charlie and the Chocolate Factory (film)
Charlie and the Chocolate Factory is a 2005 musical fantasy comedy film directed by Tim Burton and written by John August, based on the 1964 British novel of
the same name by Roald Dahl. The film stars Johnny Depp as Willy Wonka and Freddie Highmore as Charlie Bucket. The storyline follows Charlie, who wins a contest
and, along with four other contest winners, is led by Wonka on a tour of his chocolate factory, the most magnificent in the world.
</item 8>

<item 9>
Charlie and the Chocolate Factory
One day, Charlie sees a fifty - pence coin (dollar bill in the US version) buried in the snow. He then buys himself a Wonka Bar and finds the fifth golden
ticket and shows it to his parents. The ticket says he can bring any family members with him to the factory and Charlie's parents decide to allow Grandpa Joe to
go with him.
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
=== END ITEM id=2c7f95ca7f741522 ===

=== ITEM id=a2ec3c75a94cd9fa ===
Gold sentences and facts:
Sentence 0: Liza and David was a reality television series slated to air on VH1 in 2002, featuring Liza Minnelli and her then-husband, David Gest.
  Fact 0.0: Liza and David was a reality television series.
  Fact 0.1: Liza and David was slated to air on VH1 in 2002.
  Fact 0.2: Liza and David featured Liza Minnelli and her then-husband, David Gest.
Sentence 1: ``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic. That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh Groban, and Karel Gott.
  Fact 1.0: "She's Out of My Life" is a song written by American songwriter Tom Bahler.
  Fact 1.1: "She's Out of My Life" is performed by American recording artist Michael Jackson.
  Fact 1.2: It has been claimed that Bahler wrote "She's Out of My Life" about Karen Carpenter.
  Fact 1.3: Bahler stated that he had already written the song by the time he and Karen became romantic.
  Fact 1.4: Bahler stated that the song was written more about Rhonda Rivera.
  Fact 1.5: Bahler stated that he and Rhonda Rivera had been together for two years.
  Fact 1.6: Bahler stated that he started dating Karen after he and Rhonda Rivera broke up.
  Fact 1.7: The song has been covered by a variety of artists.
  Fact 1.8: The song has been covered by Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh Groban, and Karel Gott.
Sentence 2: Michael Jackson: The Life of an Icon is a documentary film about pop singer Michael Jackson produced by his friend, David Gest. The film features footage of the beginning of The Jackson 5, Jackson's solo career and the child molestation accusations made against him. It also has interviews with Jackson's mother, Katherine, and siblings, Tito and Rebbie Jackson, as well as other artists—who were inspired by him and had met him before his death—including Whitney Houston, Smokey Robinson and Dionne Warwick. The film was released on DVD and Blu-ray on November 2, 2011.
  Fact 2.0: Michael Jackson: The Life of an Icon is a documentary film about pop singer Michael Jackson.
  Fact 2.1: Michael Jackson: The Life of an Icon was produced by David Gest, a friend of Jackson.
  Fact 2.2: The documentary features footage of the beginning of The Jackson 5.
  Fact 2.3: The documentary features footage of Jackson's solo career.
  Fact 2.4: The documentary features footage of the child molestation accusations made against Jackson.
  Fact 2.5: The documentary has interviews with Jackson's mother, Katherine.
  Fact 2.6: The documentary has interviews with Jackson's siblings, Tito and Rebbie Jackson.
  Fact 2.7: The documentary has interviews with other artists who were inspired by Jackson and had met him before his death.
  Fact 2.8: The other artists interviewed include Whitney Houston, Smokey Robinson and Dionne Warwick.
  Fact 2.9: The documentary was released on DVD and Blu-ray on November 2, 2011.

Retrieved items:
<item 1>
Tantalizingly Hot
Tantalizingly Hot is the sixth album by American recording artist Stephanie Mills, released in 1982 and was produced by James Mtume & Reggie Lucas and Ashford &
Simpson. It was her first release, by default, on Casablanca Records. In 1981, oil magnate and industrialist Marvin Davis (1925–2004) and financier Marc Rich
(1934–2013) bought Twentieth Century-Fox Film Corporation, which owned her previous label, 20th Century-Fox Records, for a grand total of $703 million.
</item 1>

<item 2>
One Hour with You
The film is a musical remake of "The Marriage Circle" (1924), the second film that Lubitsch made in the United States. In 1932, "One Hour with You" was
nominated for the Academy Award for Best Picture.
</item 2>

<item 3>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 3>

<item 4>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 4>

<item 5>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 5>

<item 6>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 6>

<item 7>
Because You're Mine
Because You're Mine is a 1952 musical comedy film starring Mario Lanza. Directed by Alexander Hall, the film also stars Doretta Morrow, James Whitmore, and Dean
Miller.
</item 7>

<item 8>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 8>

<item 9>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 9>

<item 10>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 10>

<item 11>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 11>

<item 12>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 12>

<item 13>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 13>

<item 14>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 14>

<item 15>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 15>

<item 16>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 16>

<item 17>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 17>

<item 18>
The Mile End Sessions
The Mile End Sessions is the seventh album by solo artist David Usher. It was released on September 14, 2010 and is composed mostly of previously released songs
re-recorded in acoustic arrangements. There were two singles released off the record.
</item 18>

<item 19>
I'm Still in Love with You (Al Green album)
I'm Still in Love with You is the fifth studio album by the American gospel and soul singer Al Green, released on October 23, 1972, on Hi Records. Recording
sessions took place during 1972. The album was produced solely by Willie Mitchell. The album peaked at number four on the US "Billboard" 200 and number one on
the US Top R&B/Hip-Hop Albums and produced four singles: "Love and Happiness" which was rated ninety-eight on "Rolling Stones"'s 500 Greatest Songs of All Time
as well as "I'm Still in Love with You" and "Look What You Done for Me" which were top five hits on the US Pop Chart. In 2003, the album was ranked number 285
on the 500 greatest albums of all time by "Rolling Stone".
</item 19>

<item 20>
Michael Jackson: The Life of an Icon
Michael Jackson: The Life of an Icon is a documentary film about pop singer Michael Jackson produced by his friend, David Gest. The film features footage of the
beginning of The Jackson 5, Jackson's solo career and the child molestation accusations made against him. It also has interviews with Jackson's mother,
Katherine, and siblings, Tito and Rebbie Jackson, as well as other artists—who were inspired by him and had met him before his death—including Whitney Houston,
Smokey Robinson and Dionne Warwick. The film was released on DVD and Blu-ray on November 2, 2011.
</item 20>

<item 21>
Three for Shepp
Three for Shepp is the debut album by American saxophonist Marion Brown featuring performances recorded in 1966 for the Impulse! label.
</item 21>

<item 22>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 22>

<item 23>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 23>

<item 24>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 24>

<item 25>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 25>

<item 26>
Hannah Banana
She added that she is a fan herself, and ``was very impressed by the way Family Guy developed the episode, ''and thought it was`` a huge compliment for them to
refer to Miley as the ``perfect popstar.'' ''After voicing Cyrus, Marie was called back to Family Guy to voice Meg's friend Beth for`` several upcoming
episodes.'' Marie described Beth as a girl that is ``rarely addressed in conversation but loves to chime in whenever she can. ''The song in the episode sung by
Cyrus was written by Chevapravatdumrong, and composed and performed by Family Guy composer Walter Murphy.
</item 26>

<item 27>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 27>

<item 28>
List of show business families
Actress / director / singer Phylicia Rashād is the older sister of performer Debbie Allen, who is married to former NBA basketball player, Norm Nixon. Phylicia
Rashād is the former spouse of both Victor Willis, former lead singer of the group Village People, and former NFL football player turned sportscaster, Ahmad
Rashād. Phylicia and Ahmad Rashād are the parents of actress Condola Rashād.
</item 28>

<item 29>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 29>

<item 30>
Dirty Dancing
"Dirty Dancing" is based in large part on screenwriter Eleanor Bergstein's own childhood: she is the younger daughter of a Jewish doctor from New York and had
spent summers with her family in the Catskills where she participated in "Dirty Dancing" competitions; she was also nicknamed "Baby" herself as a girl. In 1980,
Bergstein wrote a screenplay for the Michael Douglas film, "It's My Turn", however the producers cut an erotic dancing scene from the script, prompting her to
conceive a new story that took inspiration from her youth dance competitions. In 1984, she pitched the idea to MGM executive Eileen Miselle, who liked it and
teamed Bergstein with producer Linda Gottlieb. They set the film in 1963, with the character of Baby based on Bergstein's own life and the character of Johnny
based on the stories of Michael Terrace, a dance instructor whom Bergstein met in the Catskills in 1985 while she was researching the story. She finished the
script in November 1985, but management changes at MGM put the script into turnaround, or limbo.
</item 30>

<item 31>
Marni Nixon
In 1962, she also sang Wood's high notes in Gypsy. For My Fair Lady in 1964, she again worked with the female lead of the film, Audrey Hepburn, to perform the
songs of Hepburn's character Eliza. Because of her uncredited dubbing work in these films, Time magazine called her`` The Ghostess with the Mostest''.
</item 31>

<item 32>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 32>

<item 33>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 33>

<item 34>
She's a Rainbow
London Genre Psychedelic pop baroque pop psychedelic rock Length 2: 48 (US promo single edit) 4: 10 (US single) 4: 35 (album version) Label London (US) Decca
(UK) Songwriter (s) Jagger / Richards Producer (s) The Rolling Stones The Rolling Stones US singles chronology ``In Another Land ''(1967)`` She's a Rainbow''
(1967) ``Jumpin 'Jack Flash ''(1968) Their Satanic Majesties Request track listing 10 tracks Side one`` Sing This All Together'' ``Citadel ''`` In Another
Land'' ``2000 Man ''`` Sing This All Together (See What Happens)'' Side two ``She's a Rainbow ''`` The Lantern'' ``Gomper ''`` 2000 Light Years from Home'' ``On
with the Show ''
</item 34>

<item 35>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 35>

<item 36>
The Two of Us: My Life with John Thaw
The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of
both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
</item 36>

<item 37>
Living Out Loud
Living Out Loud is a 1998 comedy-drama film written and directed by Richard LaGravenese and set in New York City, starring Holly Hunter, Danny DeVito, Queen
Latifah, Martin Donovan, and Elias Koteas.
</item 37>

<item 38>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 38>

<item 39>
Imitation of Life (1959 film)
The cast also features Sandra Dee, Dan O'Herlihy, Susan Kohner, Robert Alda and Juanita Moore as Annie Johnson. Kohner and Moore received Academy Award
nominations for their performances. Gospel music star Mahalia Jackson appears as a church choir soloist.
</item 39>

<item 40>
The Truth About Men
The Truth About Men is the eighth studio album released by American country music artist Tracy Byrd and written by Paul Overstreet, Rory Lee Feek and Tim
Johnson. Released in 2003 as his final album for RCA Nashville, it features the singles "The Truth About Men", "Drinkin' Bone", and "How'd I Wind Up in
Jamaica". Before its release, Byrd charted in the country top 40 with the single "Lately (Been Dreamin' 'bout Babies)", which does not appear on the album.
</item 40>

<item 41>
Music Is My Life
Music Is My Life is the seventh studio album by Billy Preston, released in 1972. The album contains Preston's first number 1 single, "Will It Go Round in
Circles", and a cover of the Beatles' song "Blackbird". It is also the first of his albums to feature his future A&M Records label-mates the Brothers Johnson.
Another track, "God Loves You", was issued on a single as the B-side of "Slaughter", Preston's theme song for the 1972 film of the same name.
</item 41>

<item 42>
Love, Life and Feelings
Love, Life and Feelings is the 21st studio album from Shirley Bassey, released in 1976 on the United Artists label.
</item 42>

<item 43>
Love Has Come for You
Love Has Come for You is a 2013 bluegrass music CD featuring a 13 song collaboration of original songs by Steve Martin (music) and Edie Brickell (lyrics). The
album cover art is a painting entitled "After Dinner Drinks" (2008) by Martin Mull; the original work is in Steve Martin's personal art collection. Produced by
Peter Asher, the album features musical appearances by Esperanza Spalding, Sara Watkins, Waddy Wachtel and others. The record also features all five members of
Steep Canyon Rangers who would back Martin and Brickell for the duration of the tour following the record release.
</item 43>

<item 44>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 44>

<item 45>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 45>

<item 46>
Back to Black
Back to Black is the second and final studio album by English singer and songwriter Amy Winehouse, released on 27 October 2006 by Island Records. Winehouse
predominantly based the album on her tumultuous relationship with then-ex-boyfriend and future husband Blake Fielder-Civil, who temporarily left her to pursue
his previous ex-girlfriend. Their short-lived separation spurred her to create an album that explores the themes of guilt, grief, infidelity and heartbreak in a
relationship.
</item 46>

<item 47>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 47>

<item 48>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 48>

<item 49>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 49>

<item 50>
The Education of Shelby Knox
The Education of Shelby Knox is 2005 documentary film that tells the coming-of-age story of public speaker and feminist Shelby Knox, a teenager who joins a
campaign for comprehensive sex education in the high schools of Lubbock, Texas. TEOSK was an official selection of the Sundance Film Festival in 2005 and aired
on PBS’ "P.O.V." series that same year. It was directed and produced by Marion Lipschutz and Rose Rosenblatt.
</item 50>

<item 51>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 51>

<item 52>
Tryin' to Live My Life Without You
``Trying to Live My Life Without You ''or`` Tryin 'to Live My Life Without You'' is a song written by Eugene Williams, originally popularized by soul singer
Otis Clay. In early 1973 it reached # 102 on the Billboard Bubbling Under chart. It has since been covered by several other artists, most notably Bob Seger on
his 1981 Nine Tonight album, and Brinsley Schwarz. On February 17, 1973, Clay performed the song on Soul Train.
</item 52>

<item 53>
You're the Best Thing That Ever Happened to Me
``You're the Best Thing That Ever Happened To Me ''Single by Ray Price from the album You're the Best Thing That Ever Happened To Me B - side`` What Kind of
Love is This'' Released July 1973 (U.S.) Format 7 ''Recorded ca. May 1973 Genre Country Length 3: 50 Label Columbia 45889 Songwriter (s) Jim Weatherly Producer
(s) Don Law Ray Price singles chronology ``She's Got to Be a Saint'' (1972)`` You're the Best Thing That Ever Happened To Me ''(1973) ``Storms of Troubled
Times'' (1974)`` She's Got to Be a Saint ''(1972) ``You're the Best Thing That Ever Happened to Me'' (1973)`` Storms of Troubled Times ''(1974)
</item 53>

<item 54>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 54>

<item 55>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 55>

<item 56>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 56>

<item 57>
Suga Mama
The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina
Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for
the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of
the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and
riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles
rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had
never previously been on mechanical bull.
</item 57>

<item 58>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 58>

<item 59>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 59>

<item 60>
Mother-in-Law (song)
"Mother-in-Law" is a 1961 song recorded by Ernie K-Doe. It was a number-one hit in the U.S. on both the "Billboard" Hot 100 chart and the "Billboard" R&B chart.
The song was written and produced by Allen Toussaint, who also played the piano solo. It was issued by Minit Records.
</item 60>

<item 61>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 61>

<item 62>
Lina Medina
Medina has never revealed the father of the child nor the circumstances of her impregnation. Escomel suggested that she might not actually know herself, as she
"couldn't give precise responses". Lina's father was arrested on suspicion of child sexual abuse, but he was released due to lack of evidence and the biological
father was never identified. Her son grew up healthy. He died in 1979 at the age of 40.In young adulthood, Medina worked as a secretary in the Lima clinic of
Lozada, which gave her an education and helped put her son through high school. She married Raúl Jurado, who fathered her second son in 1972. As of 2002, they
lived in a poor district of Lima known as "Chicago Chico". She refused an interview with Reuters that year, just as she had turned away many reporters in years
past.
</item 62>

<item 63>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 63>

<item 64>
How Little We Know
``How Little We Know ''is a song written by written by Hoagy Carmichael and Johnny Mercer for the 1944 film To Have and Have Not, where it is performed by the
character`` Slim'' played by Lauren Bacall. A young Andy Williams recorded the song for the film as a possible alternative track to dub Bacall's low voice.
Bacall said they used her singing. After the film's release it was a hit recording sung by Judy Johnson.
</item 64>

<item 65>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 65>

<item 66>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 66>

<item 67>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 67>

<item 68>
Stayin' Alive
The music video for the song is of a completely different concept from Saturday Night Fever. It depicts the group singing the song on an abandoned subway
terminal set at MGM Studios, directly adjacent to the one where Sgt. Pepper's Lonely Hearts Club Band was being filmed at the same time. This set featured
buildings and a train station, among others.
</item 68>

<item 69>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 69>

<item 70>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 70>

<item 71>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 71>

<item 72>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 72>

<item 73>
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 73>

<item 74>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 74>

<item 75>
The Two Sides of the Smothers Brothers
The Two Sides of the Smothers Brothers (released September 1, 1962 on Mercury Records) is the second comedy album by the Smothers Brothers. Side A (tracks 1-6)
consisted of comedy and was recorded at The Crystal Palace in St. Louis during a live performance. Side B (tracks 7-12) was recorded at the Bell Sound Studio in
New York City with a full orchestra and represented the singing side of the boys. It reached number 26 on the "Billboard" Pop Albums chart.
</item 75>

<item 76>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 76>

<item 77>
Finding Fela
Finding Fela is a 2014 documentary film by Oscar-winning director Alex Gibney, portraying and analysing the life of pioneering musician Fela Kuti. The film had
its world premiere at the 2014 Sundance Film Festival on January 17, 2014.
</item 77>

<item 78>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 78>

<item 79>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 79>

<item 80>
Tell the Truth and Run: George Seldes and the American Press
Tell the Truth and Run: George Seldes and the American Press is a 1996 documentary film about the author and critic George Seldes directed by Rick Goldsmith. It
was nominated for an Academy Award for Best Documentary Feature.
</item 80>

<item 81>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 81>

<item 82>
Melville J. Herskovits
Melville Jean Herskovits (September 10, 1895 – February 25, 1963) was an American anthropologist who helped establish African and African-American studies in
American academia. He is known for exploring the cultural continuity from African cultures as expressed in African-American communities. He worked with his wife
Frances (Shapiro) Herskovits, also an anthropologist, in the field in South America, the Caribbean and Africa. They jointly wrote several books and monographs
together.
</item 82>

<item 83>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 83>

<item 84>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 84>

<item 85>
For Someone I Love
For Someone I Love is an album by vibraphonist Milt Jackson featuring big band performances arranged by Melba Liston recorded in 1963 and released on the
Riverside label.
</item 85>

<item 86>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 86>

<item 87>
Martha Ansara
Martha Ansara (born 9 September 1942) is a documentary filmmaker whose films on social issues have won international prizes and been screened in Australia, the
UK, Europe and North America. Ansara was one of the first women in Australia to work as a cinematographer, is a full member of the Australian Cinematographers
Society (ACS) and was inducted into the ACS Hall of Fame in 2015. Martha is a Life Member of the Australian Directors Guild and a founding member of Ozdox, the
Australian Documentary Forum. She has also worked as a film lecturer and film writer and has been active in the trade union, women's and peace movements.
</item 87>

<item 88>
Madonna (entertainer)
Madonna was criticized for her performance of "Like a Virgin" at the first 1984 MTV Video Music Awards (VMA). She appeared on stage atop a giant wedding cake,
wearing a wedding dress and white gloves. The performance is noted by MTV as an iconic moment in VMA history. In later years, Madonna commented that she was
terrified of the performance. The next hit was "Material Girl" promoted by her video, a mimicry of Marilyn Monroe's performance of the song "Diamonds Are a
Girl's Best Friend" from the 1953 film Gentlemen Prefer Blondes. While filming this video, Madonna started dating actor Sean Penn. They married on her birthday
in 1985. Like a Virgin was certified diamond by the Recording Industry Association of America and sold more than 25 million copies worldwide. In February 1984,
according to the film director Sir Richard Attenborough, Madonna auditioned at the Royale Theatre on Broadway for a dance role in his movie version of A Chorus
Line using her birth-name of Ciccone, but he rejected her.
</item 88>

<item 89>
Look Who's Talking
Look Who's Talking is a 1989 American romantic comedy film written and directed by Amy Heckerling, and stars John Travolta and Kirstie Alley. Bruce Willis plays
the voice of Mollie's son, Mikey. The film features George Segal as Albert, the illegitimate father of Mikey.
</item 89>

<item 90>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 90>

<item 91>
David Lee (still photographer)
He is the younger brother of film director Spike Lee, and has done the still photography for all of his older brother's feature films with the exception of "Get
on the Bus" and "He Got Game". Other films he has done still photography for include "The Preacher's Wife", "The Best Man", "Pollock", "Made", "Eternal Sunshine
of the Spotless Mind", "American Gangster" and the television series "The Wire".
</item 91>

<item 92>
Let Me Die a Woman
Let Me Die a Woman is a 1978 semidocumentary film concerning the lives of transgender people directed and produced by exploitation film auteur Doris Wishman.
</item 92>

<item 93>
Marilou Berry
Marilou Berry is the daughter of filmmaker Josiane Balasko (née Balašković) and sculptor Philippe Berry (né Benguigui), and the niece of actor Richard Berry.
Her mother is of Croatian descent, whereas her father is of Maghrebi Jewish descent. Uninterested in school studies, she left high school and enrolled at the
Conservatoire de Paris.
</item 93>

<item 94>
Liza and David
Liza and David was a reality television series slated to air on VH1 in 2002, featuring Liza Minnelli and her then-husband, David Gest.
</item 94>

<item 95>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 95>

<item 96>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 96>

<item 97>
Licence to Kill (soundtrack)
``Licence to Kill ''-- Gladys Knight`` Wedding Party'' -- Ivory ``Dirty Love ''-- Tim Feehan`` Pam'' ``If You Asked Me To ''-- Patti LaBelle`` James & Felix on
Their Way to Church'' ``His Funny Valentine ''`` Sanchez Is in the Bahamas / Shark Fishing'' ``Ninja ''`` Licence Revoked''
</item 97>

<item 98>
The Jacksons: An American Dream
Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams
- Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson
(ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence
Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya
Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel
Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr.
</item 98>

<item 99>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 99>

<item 100>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 100>
=== END ITEM id=a2ec3c75a94cd9fa ===
