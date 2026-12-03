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

=== ITEM id=11a27ac34f2de66c ===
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
Bad Moms
Amy Mitchell (Mila Kunis) is a married woman in the Chicago suburbs with two children, Jane (Oona Laurence) and Dylan (Emjay Anthony), who feels overworked and
overcommitted. She works as a sales rep for a ``hip ''coffee company, prepares healthful, hand - packed lunches for her children, does most of their homework,
goes to all of their extracurricular activities, and is active in her school's PTA, run by the domineering Gwendolyn James (Christina Applegate) and her
cronies, Stacy (Jada Pinkett Smith) and Vicky (Annie Mumolo). When she catches her husband Mike (David Walton) cheating on her with a camgirl, Amy kicks him out
and attempts to keep everything together.
</item 1>

<item 2>
Where the Heart Is (2000 film)
Her estranged mother Mama Lil (Sally Field), visits after seeing her daughter on television, and disappears with the money donated by well - wishers. Sister
Husband arrives and offers to take in Novalee and Americus. Three years later, Novalee becomes a photographer with the help of Moses. When a tornado blows
through Sequoyah, Sister Husband is killed. In her memory, Novalee shoots a picture of Americus and the still - standing buckeye tree amidst the damage from the
storm. After the funeral, Novalee finds out that she is the beneficiary of Sister's estate, totaling around $40,000. Novalee builds a new home for herself and
Americus on Sister's land.
</item 2>

<item 3>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomer college friends, who attended the University of Michigan, reunite
after 15 years when one of their old comrades, Alex, commits suicide without warning. Kevin Costner was cast as Alex, but all scenes showing his face were cut.
</item 3>

<item 4>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 4>

<item 5>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 5>

<item 6>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 6>

<item 7>
The Two of Us: My Life with John Thaw
The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of
both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
</item 7>

<item 8>
Lesley Joseph
Lesley Diana Joseph (born 14 October 1945) is an English actress and broadcaster, known for playing Dorien Green in the television sitcom Birds of a Feather
from 1989 to 1998, and again since 2014. Other television credits include Absurd Person Singular (1985) and Night and Day (2001 -- 03). Her stage roles include
UK touring productions of Thoroughly Modern Millie (2005), Calendar Girls (2011) and Annie (2015). In 2018, she was nominated for the Olivier Award for Best
Supporting Actress in a Musical, for the original West End production of Young Frankenstein.
</item 8>

<item 9>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 9>

<item 10>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 10>

<item 11>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 11>

<item 12>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 12>

<item 13>
Thelma Hopkins (athlete)
Thelma Elizabeth Hopkins (born 16 March 1936 in Kingston upon Hull) is a Northern Irish athlete, who competed in the high and the long jump.
</item 13>

<item 14>
Thelma & Louise
Thelma & Louise is a 1991 American road film directed by Ridley Scott and written by Callie Khouri. It stars Geena Davis as Thelma and Susan Sarandon as Louise,
two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael Madsen, and Brad Pitt, whose career was
launched by the film.
</item 14>

<item 15>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut.
</item 15>

<item 16>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 16>

<item 17>
Cheaper by the Dozen (2003 film)
Tom's a coach at a college in Indiana, where he had 12 kids. Kate wrote a book to send to her friend to publish it. Tom receives an offer from his friend to
coach at his alma mater in Evanston, IL. Tom accepts the offer, and he and Kate make plans to move to Evanston. So the entire Baker family move there. The
setting at the Bakers' new home is tense. The situation at school is bad. When her book is ready for publication, Kate soon goes on a book tour to promote it.
Tom hires Nora & Hank to manage the little kids. When Nora & Hank arrive, the little kids plan to prank Hank, which they do. The prank makes Nora & Hank refuse
to babysit. Tom berates the young kids for their prank. Kate leaves for her book tour & Tom realizes he ca n't handle the kids on his own. He brings the
football players from work to the family's house for practicing in the living room to prepare for the big game as the children perform chores & their playtime.
But the kids cause trouble at school.
</item 17>

<item 18>
Father of the Bride (1950 film)
Father of the Bride is a 1950 American comedy film directed by Vincente Minnelli, about a man trying to cope with preparations for his daughter's upcoming
wedding. The movie stars Spencer Tracy in the titular role, Joan Bennett, Elizabeth Taylor, Don Taylor, Billie Burke, and Leo G. Carroll. It was adapted by
Frances Goodrich and Albert Hackett from the novel by Edward Streeter. Father of the Bride was nominated for Academy Awards for Best Actor in a Leading Role,
Best Picture and Best Writing, Screenplay.
</item 18>

<item 19>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 19>

<item 20>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 20>

<item 21>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 21>

<item 22>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 22>

<item 23>
Julie (TV series)
Julie is an American sitcom starring Julie Andrews which aired on ABC from May 30 to July 4, 1992. Blake Edwards, then Andrews' husband, was the director and
executive producer of the series.
</item 23>

<item 24>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 24>

<item 25>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 25>

<item 26>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 26>

<item 27>
Lucy and Ricky Ricardo
Lucy and Ethel quickly became best friends, even though Ethel was older than Lucy. Upon moving to the city, Ricky ended up getting a job headlining the Club
Tropicana where they were held over indefinitely. To Lucy, Ricky's career and days seemed so much more exciting than her days of cooking and cleaning. She
desperately wanted to be a star and constantly tried to get into Ricky's act. Ricky wanted his wife to stay home and complete her homemaking duties. However, in
spite of Ricky's reluctance and usual refusal to give her a part, Lucy usually found a way into the show.
</item 27>

<item 28>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 28>

<item 29>
Charlie's Angels
Actor Character Seasons Years 5 Kate Jackson Sabrina Duncan Main 1976 -- 1979 Farrah Fawcett Jill Munroe Main Guest 1976 -- 1977 Jaclyn Smith Kelly Garrett Main
1976 -- 1981 Cheryl Ladd Kris Munroe Main 1977 -- 1981 Shelley Hack Tiffany Welles Main 1979 -- 1980 Tanya Roberts Julie Rogers Main 1980 -- 1981 David Doyle
John Bosley Main 1976 -- 1981 John Forsythe (voice) Charles ``Charlie ''Townsend Main 1976 -- 1981
</item 29>

<item 30>
Log Lady
Margaret Lanterman (née Coulson), better known as the Log Lady, is a character in the television series Twin Peaks (1990 -- 1991), created by Mark Frost and
David Lynch. She is played by Catherine E. Coulson and appeared in both seasons of the show, the prequel film Twin Peaks: Fire Walk with Me, and the 2017
revival series.
</item 30>

<item 31>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 31>

<item 32>
Laura Hope Crews
Laura Hope Crews (December 12, 1879 -- November 12, 1942) was a leading actress of the American stage in the first decades of the 20th century who is best
remembered today for her later work as a character actress in motion pictures of the 1930s. Her best - known film role was Aunt Pittypat in Gone with the Wind.
</item 32>

<item 33>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 33>

<item 34>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 34>

<item 35>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 35>

<item 36>
Little Miss Sunshine
Little Miss Sunshine is a 2006 American comedy-drama road film and the directorial debut of the husband-wife team of Jonathan Dayton and Valerie Faris. The
screenplay was written by first-time writer Michael Arndt. The film stars Greg Kinnear, Steve Carell, Toni Collette, Paul Dano, Abigail Breslin, and Alan Arkin,
and was produced by Big Beach Films on a budget of US$8 million. Filming began on June 6, 2005 and took place over 30 days in Arizona and Southern California.
</item 36>

<item 37>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 37>

<item 38>
Thelma & Louise
Thelma & Louise is a 1991 American road film produced by Ridley Scott and Mimi Polk Gitlin, directed by Scott and written by Callie Khouri. It stars Geena Davis
as Thelma and Susan Sarandon as Louise, two friends who embark on a road trip with unforeseen consequences. The supporting cast include Harvey Keitel, Michael
Madsen, and Brad Pitt, whose career was launched by the film.
</item 38>

<item 39>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 39>

<item 40>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 40>

<item 41>
Dolores Claiborne (film)
Dolores Claiborne is a 1995 American psychological thriller drama film directed by Taylor Hackford and starring Kathy Bates, Jennifer Jason Leigh, and David
Strathairn. It is based on the novel of the same name by Stephen King. The plot focuses on the strained relationship between a mother and her daughter, largely
told through flashbacks, after her daughter arrives to her remote hometown on a Maine island where her mother has been accused of murdering the elderly woman
for whom she cared.
</item 41>

<item 42>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 42>

<item 43>
Jenny Slate
Jenny Sarah Slate (born March 25, 1982) is an American comedian, actress, voice actress and author, best known for her role as Donna Stern in Obvious Child, as
well as being the co-creator of the Marcel the Shell with Shoes On short films and children's book series. She is also known for being a cast member on Saturday
Night Live for the 2009 / 10 season and for her appearances in shows such as House of Lies, Married, Parks and Recreation, Bob's Burgers, Hello Ladies, Kroll
Show, and Girls.
</item 43>

<item 44>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 44>

<item 45>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 45>

<item 46>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 46>

<item 47>
Separate Lies
Separate Lies is a 2005 British drama film directed by Julian Fellowes, who also wrote the screenplay, updating the 1951 novel "A Way Through the Wood" by Nigel
Balchin, which had already been turned into a stage play under the title "Waiting for Gillian" in 1957. The film stars Tom Wilkinson, Emily Watson and Rupert
Everett. "Separate Lies" marked the directorial debut of Julian Fellowes, who had worked mostly as an actor and won an Academy Award with his screenplay for
Robert Altman's "Gosford Park".
</item 47>

<item 48>
Mara Wilson
Mara Elizabeth Wilson (born July 24, 1987) is an American writer and former child actress. She is known for playing Natalie Hillard in Mrs. Doubtfire (1993),
Susan Walker in Miracle on 34th Street (1994), Matilda Wormwood in Matilda (1996) and Lily Stone in Thomas and the Magic Railroad (2000). Since retiring from
film acting, Wilson has focused on writing.
</item 48>

<item 49>
Margaret Mayo (playwright)
Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and
screenwriter.
</item 49>

<item 50>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 50>

<item 51>
When Harry Met Sally...
Columbia Pictures released When Harry Met Sally... in select cities, letting word of mouth generate interest, before gradually expanding distribution. The film
grossed $92.8 million in North America. Ephron received a British Academy Film Award, an Oscar nomination, and a Writers Guild of America Award nomination for
her screenplay. The film is ranked 23rd on AFI's 100 Years... 100 Laughs list of the top comedy films in American cinema and number 60 on Bravo's "100 Funniest
Movies". In early 2004, the film was adapted for the stage in a production starring Luke Perry and Alyson Hannigan.
</item 51>

<item 52>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 52>

<item 53>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 53>

<item 54>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 54>

<item 55>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 55>

<item 56>
Ian Holm
Holm raised his profile in 1997 with two prominent roles, as the stressed but gentle priest Vito Cornelius in The Fifth Element and the tormented plaintiff's
lawyer in The Sweet Hereafter. In 2001 he starred in From Hell as the physician Sir William Withey Gull. The same year he appeared as Bilbo Baggins in the
blockbuster film The Lord of the Rings: The Fellowship of the Ring, having previously played Bilbo's nephew Frodo Baggins in a 1981 BBC Radio adaptation of The
Lord of the Rings. He reappeared in the trilogy in The Lord of the Rings: The Return of the King (2003), for which he shared a SAG award for Outstanding
Performance by a Cast in a Motion Picture. He reprised his role as the elder Bilbo Baggins in the movie The Hobbit: An Unexpected Journey and The Hobbit: The
Battle of the Five Armies.
</item 56>

<item 57>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is best known for voicing the role of Lois Griffin on
the animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 57>

<item 58>
50 First Dates
Despite Sue's warning, Henry invites Lucy to have breakfast with him. Eventually she does, but it ends poorly when Henry unintentionally hurts Lucy's feelings.
He follows her home to apologize where Marlin and Doug instruct Henry to leave Lucy alone. Henry begins concocting ways to run into Lucy on the following days,
such as pretending to have car trouble, creating a fake road block, or by having Ula beat him up. Eventually, Marlin and Doug figure this out due to Lucy
singing The Beach Boys' ``Would n't It Be Nice ''on the days when she meets Henry.
</item 58>

<item 59>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 59>

<item 60>
Love Ranch
Love Ranch is a 2010 American drama film directed by Taylor Hackford and starring Helen Mirren, Joe Pesci, Sergio Peris-Mencheta, Gina Gershon and Bryan
Cranston. It was written by .
</item 60>

<item 61>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 61>

<item 62>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 62>

<item 63>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 63>

<item 64>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 64>

<item 65>
Alex Borstein
Alexandrea Borstein (born February 15, 1971) is an American actress, writer, producer, and comedian. She is known for voicing the role of Lois Griffin on the
animated comedy series Family Guy (1999 -- present), for which she has been nominated for multiple Primetime Emmy Awards.
</item 65>

<item 66>
The Tea Ladies
The series was produced by the same company that at the time was producing Australian versions of UK comedy shows "Father, Dear Father" and "Doctor in the
House". The producer of these programs, William G. Stewart, had earlier produced a pilot episode for a UK situation comedy series based on a group of tea ladies
and resurrected the concept as "The Tea Ladies" in Australia.
</item 66>

<item 67>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 67>

<item 68>
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 68>

<item 69>
Alice de Lencquesaing
Alice de Lencquesaing (born 11 August 1991) is a French actress who appeared in Mia Hansen-Løve's 2009 film "Father of My Children" with her father Louis-Do de
Lencquesaing. She was also in the film "Summer Hours".
</item 69>

<item 70>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut. It was filmed in Beaufort, South Carolina.
</item 70>

<item 71>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 71>

<item 72>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 72>

<item 73>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 73>

<item 74>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 74>

<item 75>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 75>

<item 76>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 76>

<item 77>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 77>

<item 78>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 78>

<item 79>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 79>

<item 80>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 80>

<item 81>
Ralph Breaks the Internet
Jane Lynch as Sergeant Tamora Jean Calhoun, the lead character of Hero's Duty and Fix - It Felix Jr.'s wife.
</item 81>

<item 82>
Grown Ups (film)
His wife Deanne (Maya Rudolph), the primary breadwinner of the family, is pregnant with another child and shares the house with her mother (Ebony Jo - Ann). Rob
(Rob Schneider), nicknamed Carrot, has been divorced three times and holds custody of his daughters Jasmine, Amber, and Bridget (Madison Riley, Jamie Chung, and
Ashley Loren). His current wife, Gloria (Joyce Van Patten), is 30 years older than him. Marcus (David Spade) is a slacker and lothario. All five friends
regularly harass each other in comedic fashion throughout the film: Lenny for being rich, Eric for being overweight, Kurt for being skinny and useless, Rob for
his continuous use of the joke`` Maize!'' and for having a much older wife, and Marcus for being sexually juvenile.
</item 82>

<item 83>
Tsilla Chelton
Tsilla Chelton (21 June 1919 – 15 July 2012) was a French actress of theatre and film, famous for playing the main role in 1990 film Tatie Danielle, in which
she was nominated for a Cesar award and as an elderly Dominican in Soeur Sourire.
</item 83>

<item 84>
Living Out Loud
Living Out Loud is a 1998 comedy-drama film written and directed by Richard LaGravenese and set in New York City, starring Holly Hunter, Danny DeVito, Queen
Latifah, Martin Donovan, and Elias Koteas.
</item 84>

<item 85>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 85>

<item 86>
Female buddy film
A female buddy film is a type of buddy film in which the main characters are females, and the film's events center on their situations. The cast may is often
mainly female, depending on the plot. "The female buddy film is a recent trend in mainstream cinema. "Thelma & Louise" with its darker themes, remains one of
the most notable female buddy films to date and had a similar popular impact as "Butch Cassidy and the Sundance Kid" in the early 1990s. Similar films also
paved the way for onscreen female friendships such as that between Evelyn Couch and Ninny Threadgoode in "Fried Green Tomatoes". Other popular duos include
those in "Waiting to Exhale" and "Walking and Talking"."
</item 86>

<item 87>
Lois Lane (Smallville)
Lois Lane is a fictional character on the television series Smallville; she was portrayed continually by Erica Durance since her first appearance in the season
four premier ``Crusade ''to the series finale. Durance began as a guest star in season four but was promoted to series regular status beginning in season five.
The character of Lois Lane, first created for comic books by Jerry Siegel and Joe Shuster in 1938 to be the love interest for Clark Kent and his alter - ego
Superman, was adapted to television in 2001 by Alfred Gough and Miles Millar -- this is the fourth time the character has been adapted into a live - action
television series.
</item 87>

<item 88>
Lisa Picard Is Famous
Lisa Picard is Famous, also known as Famous, is a 2000 comedy-drama film directed by Griffin Dunne and written by Nat DeWolf & Laura Kirk. The film stars Kirk,
DeWolf, Dunne, Daniel London, and a large number of famous actors in cameos as themselves.
</item 88>

<item 89>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 89>

<item 90>
Look Who's Talking
Look Who's Talking is a 1989 American romantic comedy film written and directed by Amy Heckerling, and stars John Travolta and Kirstie Alley. Bruce Willis plays
the voice of Mollie's son, Mikey. The film features George Segal as Albert, the illegitimate father of Mikey.
</item 90>

<item 91>
The Cleveland Show
Sanaa Lathan voices Donna Tubbs, the wife of Cleveland, stepmother of Cleveland Brown Jr., and mother of Roberta and Rallo Tubbs. In developing the character,
Lathan said that the producers ``wanted her to be educated, but to have some edge. ''Prior to voicing Donna, Lathan had only one other voice credit in a
relatively low - budget film entitled The Golden Blaze. In addition to the show, she also primarily worked as an actress in such films as Alien vs. Predator,
Love & Basketball and The Family That Preys.
</item 91>

<item 92>
List of Bewitched characters
Louise Tate (Irene Vernon, and, after Vernon's departure from the show, Kasey Rogers) is Larry's wife and Samantha's closest mortal friend. Louise Tate was
played by Irene Vernon during the first two seasons and then replaced by Kasey Rogers, who wore a short black wig to appear similar to Vernon. According to
Rogers,
</item 92>

<item 93>
Miracle on 34th Street
Maureen O'Hara as Doris Walker John Payne as Frederick M. ``Fred ''Gailey Edmund Gwenn as Kris Kringle Gene Lockhart as The Hon. Henry X. Harper Natalie Wood as
Susan Walker Porter Hall as Granville Sawyer William Frawley as Charlie Halloran Jerome Cowan as District Attorney Thomas Mara Philip Tonge as Julian
Shellhammer
</item 93>

<item 94>
A Hole in the Head
A Hole in the Head (1959) is a DeLuxe Color comedy film, in CinemaScope, directed by Frank Capra, featuring Frank Sinatra, Edward G. Robinson, Eleanor Parker,
Keenan Wynn, Carolyn Jones, Thelma Ritter, Dub Taylor, Ruby Dandridge, Eddie Hodges, and Joi Lansing, and released by United Artists. It was based upon the play
of the same name by Arnold Schulman.
</item 94>

<item 95>
Ann Perkins
Ann Perkins Parks and Recreation character First appearance ``Pilot ''Last appearance`` Ann and Chris'' (regular) ``One Last Ride ''(guest appearance) Portrayed
by Rashida Jones Information Occupation Nurse Health Department Public Relations Director of Pawnee, Indiana Spouse (s) Chris Traeger Children Oliver Perkins -
Traeger Leslie Perkins - Traeger
</item 95>

<item 96>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 96>

<item 97>
The Family Stone
The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight
girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her
sister to join her for emotional support, triggering further complications.
</item 97>

<item 98>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 98>

<item 99>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 99>

<item 100>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 100>
=== END ITEM id=11a27ac34f2de66c ===

=== ITEM id=906b74c1275328f0 ===
Gold sentences and facts:
Sentence 0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the largest completely within the state.
  Fact 0.0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland.
  Fact 0.1: There are three main river drainages for central Maryland.
  Fact 0.2: The Potomac River lies to the west of central Maryland and passes through Washington, D.C.
  Fact 0.3: The Patapsco River lies to the northeast of central Maryland and passes through Baltimore.
  Fact 0.4: The Patuxent River lies between the Potomac River and the Patapsco River.
  Fact 0.5: The Patuxent watershed had a rapidly growing population of 590,769 in 2000.
  Fact 0.6: The Patuxent River is the largest river entirely within Maryland.
  Fact 0.7: The Patuxent River is the longest river entirely within Maryland.
  Fact 0.8: The Patuxent watershed is the largest watershed completely within Maryland.
Sentence 1: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in 4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
  Fact 1.0: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years.
  Fact 1.1: A UK Kennel Club survey puts the average lifespan of the breed at 9.85 years.
  Fact 1.2: A US breed club survey puts the average lifespan of the breed at 9.4 years.
  Fact 1.3: 1 in 4 of the breed lived to 13 years or more.
  Fact 1.4: 1 in 5 of the breed do not live past 5 years.

Retrieved items:
<item 1>
Chesapeake Bay Retriever
A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in
4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
</item 1>

<item 2>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 2>

<item 3>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 3>

<item 4>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 4>

<item 5>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 5>

<item 6>
A Dog's Purpose (film)
His strong spirit is reborn and reincarnated as a newborn Retriever puppy in 1961. Toby leaves his cage at a puppy mill and is found by two garbage men who plan
to sell him for their own profit. They leave to drink and Toby is spotted locked inside their pick - up truck by a young boy named Ethan and his mother, who
rescue him from the brink of death by heatstroke. After they convince Ethan's father, the dog is allowed to stay and renamed Bailey.
</item 6>

<item 7>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 7>

<item 8>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 8>

<item 9>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 9>

<item 10>
Golden Retriever
The Golden Retriever was originally bred in Scotland in the mid-19th century. At that time, wildfowl hunting was a popular sport for the wealthy Scottish elite,
but the existing retriever breeds were inadequate for retrieving downed game from both water and land. Retrieving from both land and water was necessary because
the hunting grounds of the time were pocketed with marshy ponds and rivers. Consequently, the best water spaniels were crossed with the existing retrievers,
resulting in the establishment of the breed today known as the Golden Retriever. The Golden Retriever was first developed near Glen Affric in Scotland, at
``Guisachan '', the highland estate of Dudley Marjoribanks, 1st Baron Tweedmouth. For many years, what breeds were originally crossed was disputed, but in 1952,
the publication of Marjoribanks' breeding records from 1835 to 1890 dispelled the myth concerning the purchase of a whole troupe of Russian tracker sheepdogs
from a visiting circus; instead it details a careful line - breeding program. Commonly, the breed is said to have originated from the Russian tracker.
</item 10>
=== END ITEM id=906b74c1275328f0 ===
