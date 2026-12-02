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

=== ITEM id=e37b5b2d3e400c06 ===
Gold sentences and facts:
Sentence 0: Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual , and that , during sex , he strangled her so aggressively she had to be revived .
  Fact 0.0: Rose Stagg (played by Valene Kane) had a sexual relationship with Paul while at university.
  Fact 0.1: During a night of passion, Paul tried to strangle Rose Stagg to death.
  Fact 0.2: As the Belfast Strangler comes to the attention of the public, Rose Stagg notices the similarities.
  Fact 0.3: Rose Stagg contacts her close friend Reed Smith.
  Fact 0.4: Rose Stagg's husband was unaware the attack had taken place.
  Fact 0.5: Rose Stagg is later kidnapped and held captive by Spector.
  Fact 0.6: Rose Stagg is later found unconscious in a car trunk.
  Fact 0.7: During series three, Rose Stagg reveals that her sexual relationship with Paul was entirely consensual.
  Fact 0.8: During sex, Paul strangled Rose Stagg so aggressively that she had to be revived.
Sentence 1: Actor Character Series 1 Series 2 Series 3 Total Appearances 5 6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13 Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi Prof. Reed Smith N / A N / A 9 Richard Clements DC Rick Turner N / A N / A N / A N / A 9 Colin Morgan DS Tom Anderson N / A 9 Karen Hassan Annie Brawley N / A N / A N / A N / A 8 Jonjo O'Neill Tom Stagg N / A N / A N / A 7 Nick Lee Ned Callan N / A N / A N / A 6 Brian Milligan James Tyler N / A N / A N / A 6 Seainin Brennan Liz Tyler N / A N / A N / A N / A 5 Ben Peel DS James Olson N / A N / A 5 Ian McElhinney Morgan Monroe N / A N / A 5 Aidan McArdle Sean Healy N / A 5 Ruth Bradley Wallace N / A 5 Michael McElhatton DI Rob Breedlove N / A Frank McCusker DCI Garrett Brink N / A N / A Aisling Bea Kiera Sheridan N / A N / A Barry Ward Dr. Patrick Spencer N / A N / A Krister Henriksson Dr. August Larson N / A Laura Donnelly Sarah Kay N / A N / A Richard Coyle Dr. Joe O'Donnell N / A N / A N / A Denise Gough Dr. Alison Walden N / A N / A Seán McGinley Fr . Peter Jensen N / A N / A Genevieve O'Reilly DCI Joan Kinkead N / A N / A Martin McCann David Alvarez N / A N / A
  Fact 1.0: The cast table lists each actor's character and appearances across series one to three, with episode numbers 5 to 17 as column headers.
  Fact 1.1: Gillian Anderson plays DSI Stella Gibson, with 17 total appearances.
  Fact 1.2: Jamie Dornan plays Paul Spector, with 17 total appearances.
  Fact 1.3: John Lynch plays ACC Jim Burns, with 17 total appearances.
  Fact 1.4: Aisling Franciosi plays Katie Benedetto, with 16 total appearances.
  Fact 1.5: Bronagh Waugh plays Sally Ann Spector, with 15 total appearances.
  Fact 1.6: Niamh McGrady plays PC Danielle Ferrington, with 15 total appearances.
  Fact 1.7: Stuart Graham plays DCI Matthew Eastwood, with 13 total appearances.
  Fact 1.8: Bronágh Taggart plays DC Gail McNally, with 12 total appearances.
  Fact 1.9: Valene Kane plays Rose Stagg, with 11 total appearances.
  Fact 1.10: Emmett J. Scanlan plays DC Glen Martin, with 10 total appearances.
  Fact 1.11: Archie Panjabi plays Prof. Reed Smith, with 9 total appearances.
  Fact 1.12: Richard Clements plays DC Rick Turner, with 9 total appearances.
  Fact 1.13: Colin Morgan plays DS Tom Anderson, with 9 total appearances.
  Fact 1.14: Karen Hassan plays Annie Brawley, with 8 total appearances.
  Fact 1.15: Jonjo O'Neill plays Tom Stagg, with 7 total appearances.
  Fact 1.16: Nick Lee plays Ned Callan, with 6 total appearances.
  Fact 1.17: Brian Milligan plays James Tyler, with 6 total appearances.
  Fact 1.18: Seainin Brennan plays Liz Tyler, with 5 total appearances.
  Fact 1.19: Ben Peel plays DS James Olson, with 5 total appearances.
  Fact 1.20: Ian McElhinney plays Morgan Monroe, with 5 total appearances.
  Fact 1.21: Aidan McArdle plays Sean Healy, with 5 total appearances.
  Fact 1.22: Ruth Bradley plays Wallace, with 5 total appearances.
  Fact 1.23: Michael McElhatton plays DI Rob Breedlove.
  Fact 1.24: Frank McCusker plays DCI Garrett Brink.
  Fact 1.25: Aisling Bea plays Kiera Sheridan.
  Fact 1.26: Barry Ward plays Dr. Patrick Spencer.
  Fact 1.27: Krister Henriksson plays Dr. August Larson.
  Fact 1.28: Laura Donnelly plays Sarah Kay.
  Fact 1.29: Richard Coyle plays Dr. Joe O'Donnell.
  Fact 1.30: Denise Gough plays Dr. Alison Walden.
  Fact 1.31: Seán McGinley plays Fr. Peter Jensen.
  Fact 1.32: Genevieve O'Reilly plays DCI Joan Kinkead.
  Fact 1.33: Martin McCann plays David Alvarez.

Retrieved items:
<item 1>
List of The Fall characters
Reed Smith N / A N / A 9 Richard Clements DC Rick Turner N / A N / A N / A N / A 9 Colin Morgan DS Tom Anderson N / A 9 Karen Hassan Annie Brawley N / A N / A N
/ A N / A 8 Jonjo O'Neill Tom Stagg N / A N / A N / A 7 Nick Lee Ned Callan N / A N / A N / A 6 Brian Milligan James Tyler N / A N / A N / A 6 Seainin Brennan
Liz Tyler N / A N / A N / A N / A 5 Ben Peel DS James Olson N / A N / A 5 Ian McElhinney Morgan Monroe N / A N / A 5 Aidan McArdle Sean Healy N / A 5 Ruth
Bradley Wallace N / A 5 Michael McElhatton DI Rob Breedlove N / A Frank McCusker DCI Garrett Brink N / A N / A Aisling Bea Kiera Sheridan N / A N / A Barry Ward
Dr. Patrick Spencer N / A N / A Krister Henriksson Dr.
</item 1>

<item 2>
When Calls the Heart
He later tells her that his son died , as well as his wife . However , his wife , Nora , comes to confront him in season 2 's `` Heart 's Desire . '' Henry
Gowen is a cold , cynical man who formerly owned the coal mine . After the mine was shut down , Henry became the mayor of Hope Valley and still creates a cold ,
cynical presence whenever people are around him . Henry is highly disliked and feared in the town . He frequently uses bribery to get what he wants , which is
never for the good of the town . Rosemary `` Rosie '' LeVeaux Coulter is a flamboyant , enthusiastic actress from New York . She was briefly engaged to Jack
Thornton , but they both realized that it would n't work out . Rosie immediately disliked Elizabeth and viewed her as `` the competition , '' but eventually
came to really care about Elizabeth , even if she has a hard time showing it . At the beginning of season 2 , Rosemary began working at the cafe with Abigail
and the two quickly became friends . Spending time with Abigail helped tone down some of Rosemary 's enthusiasm and made her a more likable person .
</item 2>

<item 3>
Crazy Eyes (character)
In season two , episode three ( `` Hugs Can Be Deceiving '' ) , Eden Wiggins , and Taliyah Whitaker portray the 10 - year - old and 5 - year - old versions of
Warren . Throughout the first two seasons , it is shown that Warren aspires `` to be included '' and `` to make friends and be valued '' . The character is
known for her bantu knots , an awkward grin , and her crazy eyes . Storylines ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( June 2017 ) ( Learn how and when to remove
this template message ) Season 1 ( edit ) Suzanne is fixated on Piper Chapman ( Taylor Schilling ) at the beginning of the season . When Chapman , who has
offended prison matriarch Red ( Kate Mulgrew ) , seems hopelessly isolated , Suzanne is the only inmate not too intimidated to help her . She helps Chapman by
getting jalapeños , so she can put them in a medicinal lotion for Red 's sore back , and Red forgives Chapman .
</item 3>

<item 4>
When Calls the Heart
Rosemary even came to like Elizabeth , even if only on an acquaintance level . Truthfully , she cares about everyone in Hope Valley , especially Lee , with whom
she shares an mutual attraction . When Rosie is not spending time with Lee , talking to Abigail , or dreaming about the glamorous life of an actress , she can
often be found somewhere writing her weekly advice column for Hope Valley 's newspaper ! In season 3 , Rosemary 's friendship with Elizabeth deepened . Instead
of viewing her as an adversary , she finds a friend in Elizabeth . Throughout season 3 , Rosemary 's relationship with Lee becomes more romantic . In `` Heart
Of A Hero , '' seeing that Lee needs to spend more time at the sawmill to help the new settlers find jobs , Rosemary tells Lee that the theatre does n't have to
be built . He insists , but she says how important his job is . He smiles and tells her he will one day build her theatre , telling her that she is `` the best
part of his life . '' The couple shares in their first kiss . In `` A Gentle Heart , '' Lee is injured .
</item 4>

<item 5>
Republic of Doyle
Jake realizes he has other problems too ; his mischievous older brother , Christian makes an unexpected visit to his house , greeting him in the kitchen . After
Christian offends Jake , their relationship swiftly intensifies . The last episode of the season shows the characters ' struggle to keep their republic strong
as their relationships fall apart . Season two ( edit ) Season Two begins with Rose , Mal 's partner , dealing with the consequences of his recent heart attack
. Meanwhile , Jake and Leslie take initiatives to move past the hiccups in their relationship and move on from one another . Tinny , Jake 's niece , embarks on
an investment in order to raise personal funds , meanwhile , Mal discovers a secret that Rose has kept from him ; her mother stole her engagement ring . Jake
learns what Leslie sees their relationship as . As the season progresses , so does Tinny 's income business along with the amount of friends she makes . Jake as
well as the viewers are introduced to Allison , the crown attorney . Meanwhile , Mal and Rose experience issues in their marriage but are quickly able to
recover and move forward .
</item 5>

<item 6>
List of The Fall characters
Impressed with both his professional attitude and looks , Stella invites him to join her team . Seeing the parallels between Anderson and Spector , Stella
allows him to conduct the arrest and interviews of Paul . He is later gunned down by James Tyler whilst cuffed to the serial killer , and suffers nerve damage
as a result . After returning to active duty , Anderson is once again attacked by Spector whilst protecting Stella in an interview . Annie Brawley ( edit )
Annie Brawley ( Karen Hassan ) , a woman who is recovering from an attack by Spector in which her brother died . Suffering from memory loss and unable to
identify her attacker , Spector manipulates his way into her life . Tom Stagg ( edit ) Tom Stagg ( Jonjo O'Neill ) , Rose Stagg 's husband and a close friend of
Professor Reed Smith . He is unaware of his wife 's past relationship with Paul , and is at first ignorant to her involvement in the current case . Like Spector
, he is the father of two children . He is particularly hurt when his wife goes missing , and is the first one to raise the alarm to Gibson and her team .
</item 6>

<item 7>
List of The Fall characters
Gibson relies on her heavily during the investigative process . Rose Stagg ( edit ) Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul
whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg
notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive
by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual
, and that , during sex , he strangled her so aggressively she had to be revived . DC Glen Martin ( edit ) DC Glen Martin ( Emmett Scanlan ) , a capable
detective with a somewhat boyish attitude towards his work . Martin is an invaluable member of Gibson 's team and , during series two , takes on a more
prominent role in the decision making process . He is partnered with DC Gail McNally , and is fiercely protective of her , though not to a fault .
</item 7>

<item 8>
Fear the Walking Dead (season 1)
1 Talking Dead Fear the Walking Dead Episodes season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video
games Season One `` 400 Days '' Two Michonne Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise
of the Governor The Road to Woodbury The Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series
Television series Aaron Alden Amy Jessie Anderson Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel
Abraham Ford Gareth The Governor Gregory Beth Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly
Milton Mamet Caesar Martinez Deanna Monroe Paul `` Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol Peletier Sophia Peletier
Eugene Porter Glenn Rhee Lizzie and Mika Samuels Simon Gabriel Stokes Bob Stookey T - Dog Shane Walsh Sasha Williams Tyreese Williams Retrieved from ``
https://en.wikipedia.org/w/index.
</item 8>

<item 9>
When Calls the Heart
She has a daughter Rosaleen . In season 1 's `` A Telling Silence , '' Rosaleen has trouble in school because she misses her father so much . When she runs away
, Elizabeth finds her in the mine , feeling guilty that she did n't bring her father his lunch the day of the disaster because she wanted to play with a friend
instead . She fears her mother will blame her , but Elizabeth convinces her that Molly will `` say that she loves her more than life itself . '' Molly is
reunited with her daughter , to the joy of the town 's people . In season 2 's `` With All My Heart , '' Lee feels it 's time to `` play hard to get '' with
Rosemary , so he enlists help from Molly . She pretends to be interested in him romantically . This ploy works and Rosemary admits that she does in fact like
him . Molly is a kind woman and was among the first to welcome Elizabeth to town . Clara Stanton is the wife of Abigail 's late son Peter , and is a sweet ,
quiet , and sensitive young woman .
</item 9>

<item 10>
When Calls the Heart
2018 ( 2018 - 04 - 22 ) Cast ( edit ) Main ( edit ) Erin Krakow as Elizabeth Thatcher Thornton Daniel Lissing as Jack Thornton ( Seasons 1 - 5 ) Lori Loughlin
as Abigail Stanton Jack Wagner as Bill Avery Martin Cummins as Henry Gowen Pascale Hutton as Rosemary LeVeaux Coulter Kavan Smith as Leland Coulter Recurring (
edit ) Paul Greene as Carson Shepherd Gracyn Shinyei as Emily Montgomery Loretta Walsh as Florence Blakeley Erica Carroll as Dottie Ramsey Mark Humphrey as
Frank Hogan Johannah Newmarch as Molly Sullivan Mitchell Kummen as Gabe Montgomery Logan Williams as Miles Montgomery Ben Rosenbaum as Hickam Carter Ryan
Evancic as Cody Hastings Chelah Horsdal as Cat Montgomery Steve Bacic as Charles Spurlock Kristina Wagner as Nora Avery Aren Buchholz as Jesse Flynn Charlotte
Hegele as Julie Thatcher Andrea Brooks as Faith Carter Eva Bourne as Clara Stanton Ava Grace Cooper as Opal Max Lloyd - Jones as Tom Thornton Brooke Shields as
Charlotte Thornton Devon Weigel as Viola Thatcher Marcus Rosner as Charles Kensington Mamie Laverock as Rosaleen Sullivan Adrian Hough as Reverend
</item 10>

<item 11>
List of The Fall characters
Ch . Insp . Joan Kinkead 2.33 David Alvarez 3 References 4 External links Cast overview ( edit ) Actor Character Series 1 Series 2 Series 3 Total Appearances 5
6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto
N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13
Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi
Prof.
</item 11>

<item 12>
List of The Fall characters
List of the Fall characters - wikipedia List of the Fall characters Jump to : navigation , search The Fall , starring Gillian Anderson , is a British - Irish
drama series produced by Artists Studio and created by Allan Cubitt . It premiered in the Republic of Ireland at 21 : 30 on 12 May 2013 , and in the UK on BBC
Two at 21 : 00 on 13 May 2013 . The series features Jamie Dornan , with John Lynch , Bronagh Waugh , Stuart Graham , and Niamh McGrady . Contents ( hide ) 1
Cast overview 2 Main characters 2.1 Det . Supt . Stella Gibson 2.2 Peter Paul Spector 2.3 Asst . Ch . Constable Jim Burns 2.4 Katie Benedetto 2.5 Sally Ann
Spector 2.6 PC Danielle Ferrington 2.7 Det . Ch . Insp . Matthew Eastwood 2.8 DC Gail McNally 2.9 Rose Stagg 2.10 DC Glen Martin 2.11 Professor Reed Smith 2.12
DC Rick Turner 2.13 Det .
</item 12>

<item 13>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 13>

<item 14>
List of The Fall characters
Sgt . Tom Anderson 2.14 Annie Brawley 2.15 Tom Stagg 2.16 Ned Callan 2.17 James Tyler 2.18 Liz Tyler 2.19 Det . Sgt . James Olson 2.20 Morgan Monroe 2.21 Sean
Healy 2.22 Wallace 2.23 Det . Insp . Rob Breedlove 2.24 Det . Ch . Insp . Garrett Brink 2.25 Kiera Sheridan 2.26 Patrick Spencer 2.27 August Larson 2.28 Sarah
Kay 2.29 Joe O'Donnell 2.30 Alison Walden 2.31 Peter Jensen 2.32 Det . Ch . Insp .
</item 14>

<item 15>
List of The Fall characters
`` BBC Two Sets Premiere Date For ' The Fall ' '' . TVWise . Retrieved 1 May 2013 . External links ( edit ) The Fall at BBC Programmes The Fall on RTÉ The Fall
on Netflix The Fall on IMDb The Fall at Rotten Tomatoes The Fall Trailer at ZDF Enterprises The Fall on Facebook Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_The_Fall_characters&oldid=811099612 '' Categories : Lists of drama television characters Lists of British
television series characters Lists of Irish television series characters Hidden categories : Use dmy dates from January 2017 Use British English from January
2017 BBC programme ID not in Wikidata Talk Contents About Wikipedia Add links This page was last edited on 19 November 2017 , at 14 : 36 . About Wikipedia
</item 15>

<item 16>
When Calls the Heart
as Charles Kensington Mamie Laverock as Rosaleen Sullivan Adrian Hough as Reverend Anderson Lynda Boyd as Grace Thatcher Will Verchere - Gopaulsingh as Caleb
Dunbar Ali Skovbye as Becky Hastings Garwin Sanford as William Thatcher Laura Bertram as Mary Dunbar Derek Hamilton as Dewitt Graves Niall Matter as Shane
Cantrell ( season 4 ) Spencer Drever as Cyrus Rivera ( season 4 ) Josie Bissett as AJ Foster Characters ( edit ) This section may contain an excessive amount of
intricate detail that may only interest a specific audience . Please help by spinning off or relocating any relevant information , and removing excessive detail
that may be against Wikipedia 's inclusion policy . ( April 2018 ) ( Learn how and when to remove this template message ) Elizabeth Thatcher Thornton is an
independent , strong - minded , passionate and dedicated young teacher from the city . The middle daughter of William and Grace Thatcher , Elizabeth has two
sisters , older sister Viola and younger sister Julie .
</item 16>

<item 17>
Jessica Jones (season 2)
People do n't just heal '' . She added that Jones ' killing of Kilgrave at the end of the first season was `` a life changing experience '' and something that
would affect the character going forward . Rosenberg also stated that the season would be `` about digging deeper into this chaos and peeling back those layers
( of Jones ' life ) , just going to the core of her being '' after the first season focused on Jones ' trauma and facing her abuser . Casting ( edit ) After the
season was ordered , several main cast members revealed that they would return for the second season , including Ritter as Jessica Jones , Rachael Taylor as
Patricia `` Trish '' Walker , and Carrie - Anne Moss as Jeri Hogarth . Eka Darville also reprises his role as Malcolm Ducasse . In March 2017 , J.R. Ramirez was
cast as Oscar , which was revealed in July after the airing of his character 's death on Power . By that month , Leah Gibson had also joined the cast , in the
role of Ingrid .
</item 17>

<item 18>
When Calls the Heart
In `` A Gentle Heart , '' Lee is injured . Thinking Lee is asleep , Rosemary pours out her heart to Lee , telling him how afraid she was when she heard he had
been injured . He however hears each and every word . She told him how much she loves him and to never leave her . In the episode `` Heartbreak , '' Lee thinks
Rosemary may leave Hope Valley when she is offered a movie job in Hollywood . When she gives up the movie , seeing her future in Hope Valley with him , he asks
her to marry him . The couple weds in the season 3 finale , `` Prayers From The Heart . '' Jack serves the role of Lee 's best man . Julie Thatcher is Elizabeth
's hopeless romantic younger sister . She often gets herself into sticky situations by falling head over heels for men who are n't quite what they seem . In
season 2 she gets involved with Jack 's brother Tom , which causes trouble with her family and for Jack and Elizabeth 's relationship . Cat Montgomery is a kind
, encouraging woman in Coal Valley . She is a widow and mother of three : Gabe , Miles , and Emily .
</item 18>

<item 19>
Slasher (TV series)
Mark Ghanimé as Justin Faysal , who with husband Robin purchased several properties in Waterbury , including the storefront location that serves as Sarah 's art
gallery . Dylan Taylor as Bryan Ingram , Sarah 's father Alysa King as Rachel Ingram , Sarah 's mother Victoria Snow as Sonja Edwards , Brenda 's former
childhood friend and her intended victim in a prom night 1968 incident . Hannah Endicott - Douglas as Ariel Peterson , Heather 's missing daughter Shawn Ahmed
as Sharma , an officer in Waterbury 's police force Booth Savage as Ronald Edwards , the Mayor of Waterbury Susannah Hoffman as Marjorie Travers , a prostitute
and drug addict Season 2 : Guilty Party ( edit ) Leslie Hope as Judith Berry Lovell Adams - Gray as Peter Broome Jim Watson as Noah Jenkins Christopher Jacot as
Antoine Paulino Nunes as Mark Rankin Ty Olsson as Glenn Morgan / Benny Ironside : A former prisoner , and the sixth to die in the present . A year ago , Benny
was serving time in prison when he met a new inmate with whom he entered into a romantic relationship .
</item 19>

<item 20>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 20>
=== END ITEM id=e37b5b2d3e400c06 ===

=== ITEM id=6e1d4f2fd54dca10 ===
Gold sentences and facts:
Sentence 0: The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly .
  Fact 0.0: The Roosevelt Corollary was an addition to the Monroe Doctrine.
  Fact 0.1: President Theodore Roosevelt articulated the Roosevelt Corollary.
  Fact 0.2: Theodore Roosevelt articulated the Roosevelt Corollary in his State of the Union address in 1904.
  Fact 0.3: The Roosevelt Corollary was articulated after the Venezuela Crisis of 1902-03.
  Fact 0.4: The Roosevelt Corollary states that the United States will intervene in conflicts between European countries and Latin American countries.
  Fact 0.5: Under the Roosevelt Corollary, the United States intervenes to enforce legitimate claims of the European powers.
  Fact 0.6: Under the Roosevelt Corollary, the United States intervenes rather than having the Europeans press their claims directly.

Retrieved items:
<item 1>
American entry into World War I
However , the United States demanded that Germany respect the international agreements upon `` freedom of the seas '' , which protected neutral American ships
on the high seas from seizure or sinking by either belligerent . Furthermore , Americans insisted that the drowning of innocent civilians was barbaric and
grounds for a declaration of war . The British frequently violated America 's neutral rights by seizing ships . Wilson 's top advisor , Colonel Edward M. House
commented that , `` The British have gone as far as they possibly could in violating neutral rights , though they have done it in the most courteous way '' .
When Wilson protested British violations of American neutrality , the British backed down . German submarines torpedoed ships without warning , causing sailors
and passengers to drown . Berlin explained that submarines were so vulnerable that they dared not surface near merchant ships that might be carrying guns and
which were too small to rescue submarine crews . Britain armed most of its merchant ships with medium calibre guns that could sink a submarine , making above -
water attacks too risky . In February 1915 , the United States warned Germany about misuse of submarines . On April 22 , the German Imperial Embassy warned U.S.
</item 1>

<item 2>
Truman Doctrine
George F. Kennan ( 1904 - 2005 ) proposed the doctrine of containment in 1946 . In February 1946 , Kennan , an American diplomat in Moscow , sent his famed ``
Long Telegram '' , which predicted the Soviets would only respond to force and that the best way to handle them would be through a long - term strategy of
containment , that is stopping their geographical expansion . After the British warned that they could no longer help Greece , and following Prime Minister
Konstantinos Tsaldaris 's visit to Washington in December 1946 to ask for American assistance , the U.S. State Department formulated a plan . Aid would be given
to both Greece and Turkey , to help cool the long - standing rivalry between them . American policy makers recognized the instability of the region , fearing
that if Greece was lost to communism , Turkey would not last long . Similarly , if Turkey yielded to Soviet demands , the position of Greece would be endangered
. A regional domino effect threat therefore guided the American decision .
</item 2>

<item 3>
American entry into World War I
This sentiment played a major role in arousing fear of Germany , and suspicions regarding everyone of German descent who could not `` prove '' 100 % loyalty .
Preparedness movement ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable
sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template message ) Main article :
Preparedness Movement By 1915 , Americans were paying much more attention to the war . The sinking of the Lusitania had a strong effect on public opinion
because of the deaths of American civilians . That year , a strong `` Preparedness '' movement emerged . Proponents argued that the United States needed to
immediately build up strong naval and land forces for defensive purposes ; an unspoken assumption was that America would fight sooner or later .
</item 3>

<item 4>
Trade winds
They also learned that to reach South Africa , they needed to go far out in the ocean , head for Brazil , and around 30 ° S go east again . Following the
African coast southbound means upwind in the Southern hemisphere . In the Pacific ocean , the full wind circulation , which included both the trade wind
easterlies and higher - latitude Westerlies , was unknown to Europeans until Andres de Urdaneta 's voyage in 1565 . The captain of a sailing ship seeks a course
along which the winds can be expected to blow in the direction of travel . During the Age of Sail , the pattern of prevailing winds made various points of the
globe easy or difficult to access , and therefore had a direct effect on European empire - building and thus on modern political geography . For example ,
Manila galleons could not sail into the wind at all . By the 18th century the importance of the trade winds to England 's merchant fleet for crossing the
Atlantic Ocean had led both the general public and etymologists to identify the name with a later meaning of ' trade ' , `` ( foreign ) commerce '' .
</item 4>

<item 5>
American entry into World War I
To make the conflict seem like a better idea , he painted the conflict idealistically , stating that the war would `` make the world safe for democracy '' and
later that it would be a `` war to end war '' . The United States had a moral responsibility to enter the war , Wilson proclaimed . The future of the world was
being determined on the battlefield , and American national interest demanded a voice . Wilson 's definition of the situation won wide acclaim , and , indeed ,
has shaped America 's role in world and military affairs ever since . Wilson believed that if the Central Powers won , the consequences would be bad for the
United States . Germany would have dominated the continent and perhaps would gain control of the seas as well . Latin America could well have fallen under
Berlin 's control . The dream of spreading democracy , liberalism , and independence would have been shattered . On the other hand , if the Allies had won
without help , there was a danger they would carve up the world without regard to American commercial interests . They were already planning to use government
subsidies , tariff walls , and controlled markets to counter the competition posed by American businessmen .
</item 5>

<item 6>
Roosevelt Corollary
The Dominican experiment , like most other `` dollar diplomacy '' arrangements , proved temporary and untenable , and the United States launched a larger
military intervention in 1912 . U.S. Presidents also cited the Roosevelt Corollary as justification for U.S. intervention in Cuba ( 1906 -- 1909 ) , Nicaragua (
1909 -- 1910 , 1912 -- 1925 and 1926 -- 1933 ) , Haiti ( 1915 -- 1934 ) , and the Dominican Republic ( 1916 -- 1924 ) . Shift to the `` Good Neighbor '' policy
( edit ) Main article : Good Neighbor policy In 1928 , under President Calvin Coolidge , the Clark Memorandum -- often seen as a partial repudiation of the
Roosevelt Corollary -- stated that the U.S. did not have the right to intervene when there was a threat by European powers . Herbert Hoover also helped move the
U.S. away from the imperialist tendencies of the Roosevelt Corollary by going on good - will tours , withdrawing troops from Nicaragua and Haiti , and
abstaining from intervening in the internal affairs of neighboring countries .
</item 6>

<item 7>
Roosevelt Corollary
In 1934 , Franklin D. Roosevelt further renounced interventionism and established his `` Good Neighbor policy '' that led to the annulment of the Platt
Amendment by the Treaty of Relations with Cuba in 1934 , and the negotiation of compensation for Mexico 's nationalization of foreign - owned oil assets in 1938
. Indeed , leaving unchallenged the emergence of dictatorships like that of Fulgencio Batista in Cuba , Rafael Leonidas Trujillo in the Dominican Republic ,
Anastasio Somoza in Nicaragua , and François Duvalier in Haiti were each considered to be `` Frankenstein dictators '' due to the mishandlings of the American
occupations in the countries . The era of the Good Neighbor Policy ended with the ramp - up of the Cold War in 1945 , as the United States felt there was a
greater need to protect the western hemisphere from Soviet influence . In 1954 , Secretary of State John Foster Dulles invoked the Monroe Doctrine and the
Roosevelt Corollary at the Tenth Pan-American Conference in Caracas , denouncing the intervention of Soviet Communism in Guatemala .
</item 7>

<item 8>
List of cities in the Americas by year of foundation
Founded in 1498 , by Bartholomew Columbus . 1502 Santa Cruz del Seibo El Seibo Dominican Republic 1504 Azua de Compostela Azua Dominican Republic 1504 Santiago
de los Caballeros Santiago Dominican Republic 1505 Cotuí Sánchez Ramírez Dominican Republic 1506 Salvaleón de Higüey La Altagracia Dominican Republic 1508 Bonao
Monseñor Nouel Dominican Republic 1508 Caparra Puerto Rico United States First city founded by Europeans , although not continuously inhabited , in the United
States . Abandoned in 1521 with the removal of the capital to San Juan . 1510 Santa Maria la Antigua del Darien Urabá Colombia First city founded by Europeans
on the continent of South America . 1510 Nombre de Dios Colon Panama Oldest continuously inhabited European established settlement in Panama . 1511 Baracoa
Guantánamo Cuba Oldest continuously inhabited European established settlement in Cuba , former capital of Cuba .
</item 8>

<item 9>
Roosevelt Corollary
of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines , policies , concepts Presidential
doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama
Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell Rumsfeld Wolfowitz Policies and concepts Blowback Containment Domino theory
Non-interventionism Progressive realism Rollback Special Relationship Taiwan Relations Act United States intervention in Latin America Policy Monroe Doctrine (
1823 ) Platt Amendment ( 1901 -- 04 ) Roosevelt Corollary / Big Stick ideology ( 1904 ) Good Neighbor policy ( 1933 ) Dollar diplomacy Banana Wars Wars Mexican
-- American War ( 1846 - 48 ) Spanish -- American War ( 1898 ) Border War ( 1910 -- 19 ) United States involvement in the Mexican Revolution ( 1916 -- 19 )
Overt actions and occupations Paraguay expedition ( 1858 ) First Occupation of Cuba ( 1899 -- 1902 ) Panama -- Colombia separation and Hay -- Bunau - Varilla
Treaty ( 1903 ) Second Occupation of Cuba ( 1906 -- 09 ) Occupations of Honduras Occupation of Nicaragua (
</item 9>

<item 10>
Roosevelt Corollary
Serge Ricard of the University of Paris goes even further , stating that the Roosevelt Corollary was not merely an addendum to the earlier Monroe Doctrine ,
through which the U.S. pledged to protect the Americas from European imperialist interventions . Rather , the Roosevelt Corollary was `` an entirely new
diplomatic tenet that epitomized his ' big stick ' approach to foreign policy . '' In other words , while the Monroe Doctrine sought to bar entry to the
European empires , the Roosevelt Corollary announced the United States intention to take their place . See also ( edit ) International relations portal
Government of the United States portal United States portal Wikisource has original text related to this article : Roosevelt Corollary History of the United
States ( 1865 -- 1918 ) United States territorial acquisitions New Imperialism Dollar Diplomacy Big Stick ideology Drago Doctrine Bush Doctrine References (
edit ) Jump up ^ Theodore Roosevelt , 26th President . Prod . David Grubin . By David Grubin and Geoffrey C. Ward . Perf . Walter LaFeber . David Grubin
Productions , Inc. , 1996 .
</item 10>

<item 11>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 11>

<item 12>
Roosevelt Corollary
This was used to justify Operation PBSUCCESS that deposed the democratically elected President Jacobo Árbenz and installed the military regime of Carlos
Castillo Armas , the first in a series of military dictators in the country . Criticism ( edit ) The argument made by Mitchener and Weidenmier in 2006 in
support of the Roosevelt Corollary to the Monroe Doctrine has been criticized on the grounds that it `` represent ( s ) the one - sided approach that some
scholars bring to the study of imperialistic and hegemonic interventions and also highlight how arguments for the general utility of imperialism are
increasingly made and accepted . '' Christopher Coyne and Stephen Davies argue that a foreign policy modeled on the Roosevelt Corollary leads to negative
consequences both in national security terms and in terms of its effect on domestic politics . Critics , such as Noam Chomsky , have argued that the Roosevelt
Corollary was merely a more explicit imperialist threat , building on the Monroe Doctrine , indicating that the U.S. would intervene not only in defense of
South American states in the face of European imperialism , but would also use its muscle to obtain concessions and privileges for American corporations .
</item 12>

<item 13>
Roosevelt Corollary
The Roosevelt Corollary was an addition to the Monroe Doctrine articulated by President Theodore Roosevelt in his State of the Union address in 1904 after the
Venezuela Crisis of 1902 -- 03 . The corollary states that the United States will intervene in conflicts between European countries and Latin American countries
to enforce legitimate claims of the European powers , rather than having the Europeans press their claims directly . Roosevelt tied his policy to the Monroe
Doctrine , and it was also consistent with his foreign policy included in his Big Stick Diplomacy . Roosevelt stated that in keeping with the Monroe Doctrine ,
the United States was justified in exercising `` international police power '' to put an end to chronic unrest or wrongdoing in the Western Hemisphere . While
the Monroe Doctrine had sought to prevent European intervention , the Roosevelt Corollary was used to justify US intervention throughout the hemisphere . In
1934 , President Franklin D. Roosevelt renounced interventionism and established his Good Neighbor policy for the Western Hemisphere .
</item 13>

<item 14>
Roosevelt Corollary
It is a very nice twist on the Monroe Doctrine , and of course , it becomes very , very important because over the next 15 to 20 years , the United States will
move into Latin America about a dozen times with military force , to the point where the United States Marines become known in the area as `` State Department
Troops '' because they are always moving in to protect State Department interests and State Department policy in the Caribbean . So what Roosevelt does here ,
by redefining the Monroe Doctrine , turns out to be very historical , and it leads the United States into a period of confrontation with peoples in the
Caribbean and Central America , that was an imperative part of American imperialism . Roosevelt first used the Corollary to act in the Dominican Republic in
1904 , which at the time was severely indebted and becoming a failed state . The United States dispatched two warships and demanded the customs house be turned
over to U.S. negotiators , who then used a percentage of the proceeds to pay foreign creditors . This model -- in which United States advisors worked to
stabilize Latin American nations through temporary protectorates , staving off European action -- became known as `` dollar diplomacy '' .
</item 14>

<item 15>
Cuban War of Independence
Joseph E. Wisan wrote in an essay titled `` The Cuban Crisis As Reflected In The New York Press '' , published in `` American Imperialism '' in 1898 : `` In the
opinion of the writer , the Spanish -- American War would not have occurred had not the appearance of Hearst in New York journalism precipitated a bitter battle
for newspaper circulation . '' It has also been argued that the main reason the United States entered the war was its failed attempt to purchase Cuba from Spain
. Further information : Propaganda of the Spanish -- American War Hostilities started hours after the declaration of war when a contingent of US Navy ships
under Admiral William T. Sampson blockaded several Cuban ports . The Americans decided to invade Cuba and to start in Oriente , where the Cubans had almost
absolute control . They cooperated by establishing a beachhead and protecting the U.S. landing in Daiquiri . The first U.S. objective was to capture the city of
Santiago de Cuba in order to destroy Linares ' army and Cervera 's fleet .
</item 15>

<item 16>
Roosevelt Corollary
Contents ( hide ) 1 Use 1.1 Shift to the `` Good Neighbor '' policy 2 Criticism 3 See also 4 References 5 Bibliography Use ( edit ) See also : Overseas
interventions of the United States The Roosevelt Corollary was an addition to the Monroe Doctrine ; however , it could be seen as a departure . While the Monroe
Doctrine said European countries should stay out of Latin America , the Roosevelt Corollary took this further to say he had the right to exercise military force
in Latin American countries to keep European countries out . Historian Walter LaFeber wrote ( Roosevelt ) essentially turns the Monroe Doctrine on its head and
toes says the Europeans should stay out , but the United States has the right , under the doctrine , to go in to exercise police power to keep the Europeans out
of the way .
</item 16>

<item 17>
Truman Doctrine
Tajikistan Turkmenistan Uzbekistan East China Hong Kong Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives
Nepal Pakistan ( military relations ) Sri Lanka Southeast Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West
Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab
Emirates Yemen Europe East Belarus Bulgaria Czech Republic Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland
Latvia Lithuania Norway Sweden United Kingdom South Andorra Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San
Marino Serbia Slovenia Spain Vatican City West Austria Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji
Kiribati Marshall Islands Micronesia Nauru New Zealand Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii
Republic of Texas Russian Empire Soviet Union Multilateral relations Arab League European Union Latin America United Nations Third Border Initiative
International organizations ( hide ) Doctrines , policies , concepts Presidential doctrines Proclamation of Neutrality Monroe Roosevelt Corollary Good Neighbor
policy Truman Eisenhower Kennedy Johnson Nixon Carter Reagan Clinton Bush Obama Other doctrines Lodge Corollary Stimson Kirkpatrick Weinberger Powell
</item 17>

<item 18>
American entry into World War I
American Catholic bishops maintained a general silence toward the issue of intervention . Millions of Catholics lived in both warring camps , and Catholic
Americans tended to split on ethnic lines in their opinions toward American involvement in the war . At the time , heavily Catholic towns and cities in the East
and Midwest often contained multiple parishes , each serving a single ethnic group , such as Irish , German , Italian , Polish , or English . American Catholics
of Irish and German descent opposed intervention most strongly . Pope Benedict XV made several attempts to negotiate a peace . All of his efforts were rebuffed
by both the Allies and the Germans , and throughout the war the Vatican maintained a policy of strict neutrality . Jewish Americans ( edit ) Jewish American
sympathies likewise broke along ethnic lines , with recently arrived Yiddish speaking Jews inclined to Zionism , and the established German - American Jewish
community largely opposed to it . In 1914 -- 1916 , there were few Jewish forces in favor of American entry into the war . Many regarded Britain as hostile to
Jewish interests . New York City , with its well - organized element numbering 1.5 million Jews , was the center of antiwar activism .
</item 18>

<item 19>
Roosevelt Corollary
Econ Journal Watch , 4 ( 1 ) , 3 - 45 . Glickman , Robert Jay . Norteamérica vis - à - vis Hispanoamérica : ¿ opposición o asociación ? Toronto : Canadian
Academy of the Arts , 2005 . ISBN 0 - 921907 - 09 - 5 . Meiertöns , Heiko ( 2010 ) The Doctrines of US Security Policy - An Evaluation under International Law ,
Cambridge University Press , ISBN 978 - 0 - 521 - 76648 - 7 . Mitchell , Nancy . The Danger of Dreams : German and American Imperialism in Latin America ( 1999
) , Mitchener , Kris James , and Marc Weidenmier . `` Empire , public goods , and the Roosevelt Corollary . '' Journal of Economic History ( 2005 ) 64 # 5 pp
658 + Rabe , Stephen G. `` Theodore Roosevelt , the Panama Canal and the Roosevelt Corollary : Sphere of Influence Diplomacy , '' ch 16 in Serge Ricard , ed.
</item 19>

<item 20>
Roosevelt Corollary
Latin America -- United States relations Retrieved from `` https://en.wikipedia.org/w/index.php?title=Roosevelt_Corollary&oldid=815269793 '' Categories :
Foreign policy doctrines of the United States Hegemony Banana Wars Presidency of Theodore Roosevelt History of the United States ( 1865 -- 1918 ) History of
United States expansionism 1904 in international relations 1904 in the United States Hidden categories : CS1 errors : dates Use dmy dates from March 2011 Talk
Contents About Wikipedia Deutsch Español Esperanto Euskara Français 贛 語 한국어 Bahasa Indonesia Italiano Polski Português Edit links This page was last edited on
13 December 2017 , at 20 : 57 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site
, you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization .
About Wikipedia
</item 20>
=== END ITEM id=6e1d4f2fd54dca10 ===

=== ITEM id=d86c59c8850ce1be ===
Gold sentences and facts:
Sentence 0: Rosario Castellanos Figueroa (] ; 25 May 1925 – 7 August 1974) was a Mexican poet and author.
  Fact 0.0: Rosario Castellanos Figueroa was born on 25 May 1925.
  Fact 0.1: Rosario Castellanos Figueroa died on 7 August 1974.
  Fact 0.2: Rosario Castellanos Figueroa was a Mexican poet.
  Fact 0.3: Rosario Castellanos Figueroa was a Mexican author.
Sentence 1: Lucy Maud Montgomery {'1': ", '2': ", '3': ", '4': "} (November 30, 1874 – April 24, 1942) published as L.M. Montgomery, was a Canadian author best known for a series of novels beginning in 1908 with "Anne of Green Gables".
  Fact 1.0: Lucy Maud Montgomery was born on November 30, 1874.
  Fact 1.1: Lucy Maud Montgomery died on April 24, 1942.
  Fact 1.2: Lucy Maud Montgomery published as L.M. Montgomery.
  Fact 1.3: Lucy Maud Montgomery was a Canadian author.
  Fact 1.4: Lucy Maud Montgomery is best known for a series of novels.
  Fact 1.5: The series of novels began in 1908 with Anne of Green Gables.

Retrieved items:
<item 1>
Alice Munro
Alice Ann Munro ( , "née" Laidlaw ; born 10 July 1931) is a Canadian short story writer and Nobel Prize winner.

 Munro's work has been described as having revolutionized the architecture of short stories, especially in its tendency to move forward and backward in time.

 Her stories have been said to "embed more than announce, reveal more than parade."
</item 1>

<item 2>
L.M. Montgomery's Anne of Green Gables
L.M. Montgomery's Anne of Green Gables is a Canadian television film based on Lucy Maud Montgomery's novel of the same name.

 It first aired on YTV on February 15, 2016 and starred Ella Ballentine, Martin Sheen and Sara Botsford.

 Montgomery's granddaughter, Kate Macdonald Butler, was one of the film's executive producers.

 The film's world premiere was held February 2, 2016 at the Canadian Museum of History.
</item 2>

<item 3>
Mabel May
Henrietta Mabel May (September 11, 1877 – October 8, 1971), was a Canadian artist in the early 20th century and an organizer of women artists.

 Based in Quebec early in her career, and later in her life, Vancouver, she was a well-known painter and member of multiple important Canadian artist groups,
including the Art Association of Montreal, the Beaver Hall Group and the Canadian Group of Painters.

 Her works have been displayed at the Canadian War Memorial, National Gallery, the Vancouver Art Gallery and many smaller galleries throughout Quebec.

 She has been commonly referred to as the “Emily Carr of Montreal” due to her interest in landscape and nature focused artwork.

 Her artwork was mostly influenced by her avid interest in French Impressionists.
</item 3>

<item 4>
The entries profile writers, scholars, artists, publishers, and advocates. Highlights include computer scientist Nuria Oliver’s data-science leadership and
human-behavior research; Helen Keller’s childhood story “The Frost King”; Booker Prize winner Keri Hulme; Alice Walker’s Pulitzer-winning *The Color Purple* and
anti-FGM work; and Lucille Watahomigie’s Hualapai language revitalization. Others include novelists Sarra Manning and Kim Edwards, poet Tara Betts
</item 4>

<item 5>
Emily's Quest
Emily's Quest is a novel and the last of the "Emily" trilogy by Lucy Maud Montgomery.

 After finishing "Emily Climbs", Montgomery suspended writing "Emily's Quest" and published "The Blue Castle"; she resumed writing and published in 1927.
</item 5>

<item 6>
Anne of Green Gables
Anne of Green Gables is a 1908 novel by Canadian author Lucy Maud Montgomery (published as L. M. Montgomery).

 Written for all ages, it has been considered a children's novel since the mid-twentieth century.

 It recounts the adventures of Anne Shirley, an 11-year-old orphan girl who is mistakenly sent to Matthew and Marilla Cuthbert, a middle-aged brother and sister
who had intended to adopt a boy to help them on their farm in the fictional town of Avonlea on Prince Edward Island.

 The novel recounts how Anne makes her way with the Cuthberts, in school, and within the town.
</item 6>

<item 7>
The entries profile writers, artists, scholars, and public figures across literature, journalism, film, and politics. Highlights include Thomas Merton, the
Catholic monk and writer honored by a peace award and studied by an international society; W. Somerset Maugham, whose namesake prize supports young writers’
travel; and notable authors such as Mencken, Orwell, Updike, Malamud, Chatwin, and Gass. Other topics include literary awards, bibliographies, influential
editors, Camb
</item 7>

<item 8>
Rea Wilmshurst
Rea Wilmshurst (August 10, 1941 – March 22, 1996) graduated from the University of Toronto with a degree in English in 1970.

 She went on to edit eight volumes of Lucy Maud Montgomery's previously unknown short stories and publish them through McClelland & Stewart.

 In 1985, she published a bibliography of Montgomery's short stories, poems, and articles.

 Wilmshurst was also an editorial assistant for the projects that compiled the Collected Works of John Stuart Mill and the Collected Works of Samuel Taylor
Coleridge.
</item 8>

<item 9>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 9>

<item 10>
Marisha Chamberlin
Marisha Anne Chamberlain (born January 6, 1952) is an American writer.

 Her most recent work, the libretto for "Mortals & Angels", a collaboration with American composer Carol Barnett, premiered at Carnegie Hall in 2016, a
companion piece to their widely produced collaborative piece, "The World Beloved: A Bluegrass Mass".

 Her stage plays, both original works and adaptations are widely produced.

 Her debut novel, "The Rose Variations", was published by Soho Press in 2009.

 Her play, "Scheherazade", won the Dramatists Guild/CBS National Award, and in her screenplay version, played on public television across the country, and was
screened at the British Film Institute Festival in the category of Best of American Public Television.
</item 10>

<item 11>
The entries profile women in literature, theatre, music, visual art, business, and activism. Highlights include Pearson CEO Marjorie Scardino, the first woman
to lead a FTSE 100 company; Nobel-winning short-story writer Alice Munro; actress Elizabeth Taylor; pioneering Restoration writer Aphra Behn; and Aboriginal
activist Mum Shirl. They also cover Lucy Maud Montgomery’s Anne novels, Jean Webster’s *When Patty Went to College*, Margaret Landon’s *Anna and the King
</item 11>

<item 12>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 12>

<item 13>
Anne of Ingleside
Anne of Ingleside is a children's novel by Canadian author Lucy Maud Montgomery.

 It was first published in July 1939 by McClelland and Stewart (Toronto) and the Frederick A. Stokes Company (New York).

 It is the tenth of eleven books that feature the character of Anne Shirley, and Montgomery's final published novel.

 (Two novels that occur later in the "Anne" chronology were actually published years earlier.

 As well, the short story collection "The Blythes Are Quoted", written in 1941/42, but not published until 2009, concludes the Anne chronology.)
</item 13>

<item 14>
Lucy Maud Montgomery
Lucy Maud Montgomery {'1': ", '2': ", '3': ", '4': "} (November 30, 1874 – April 24, 1942) published as L.M. Montgomery, was a Canadian author best known for a
series of novels beginning in 1908 with "Anne of Green Gables".

 The book was an immediate success.

 The central character, Anne Shirley, an orphaned girl, made Montgomery famous in her lifetime and gave her an international following.
</item 14>

<item 15>
Douglas Hill
Douglas Arthur Hill (6 April 1935 – 21 June 2007) was a Canadian science fiction author, editor and reviewer.

 He was born in Brandon, Manitoba, the son of a railroad engineer, and was raised in Prince Albert, Saskatchewan.

 An avid science fiction reader from an early age, he studied English at the University of Saskatchewan (where he earned an Honours B.A. in 1957) and at the
University of Toronto.

 He married fellow writer and U. of S. alumna Gail Robinson (writer) in 1958; they moved to Britain in 1959, where he worked as a freelance writer and editor
for Aldus Books.

 In 1967–1968 he served as Assistant Editor of the controversial "New Worlds" science fiction magazine under Michael Moorcock.
</item 15>

<item 16>
Rosario Castellanos
Rosario Castellanos Figueroa (] ; 25 May 1925 – 7 August 1974) was a Mexican poet and author.

 Along with the other members of the Generation of 1950 (the poets who wrote following the Second World War, influenced by César Vallejo and others), she was
one of Mexico's most important literary voices in the last century.

 Throughout her life, she wrote eloquently about issues of cultural and gender oppression, and her work has influenced feminist theory and cultural studies.

 Though she died young, she opened the door of Mexican literature to women, and left a legacy that still resonates today.
</item 16>

<item 17>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 17>

<item 18>
Anne Shirley
Anne Shirley is a fictional character introduced in the 1908 novel "Anne of Green Gables" by Lucy Maud Montgomery.

 Montgomery wrote in her journal that the idea for Anne's story came from relatives who, planning to adopt an orphaned boy, received a girl instead.

 Anne Shirley's appearance was inspired by a photograph which Montgomery clipped from the Metropolitan Magazine and kept, unaware of the model's identity as the
1900s Gibson Girl Evelyn Nesbit.
</item 18>

<item 19>
Mollie Gillen
Mollie Gillen (née Woolnough; 1908–2009) was an Australian historian, researcher, writer and novelist.

 Her work on the First Fleet, in "The search for John Small," "First Fleeter" and The Founders of Australia: A Biographical Dictionary of the First Fleet,
explored the idea that many of the founding families of Australia were descended from the convict population, rather than those sent to guard them.

 Gillen's article Maud Montgomery: The Girl Who Wrote Green Gables instigated a new era in scholarship on Lucy Maud Montgomery.
</item 19>

<item 20>
Lois McMaster Bujold
Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.

 She is one of the most acclaimed writers in her field, having won the Hugo Award for best novel four times, matching Robert A. Heinlein's record, not counting
his Retro Hugo.

 Her novella "The Mountains of Mourning" won both the Hugo Award and Nebula Award.

 In the fantasy genre, "The Curse of Chalion" won the Mythopoeic Award for Adult Literature and was nominated for the 2002 World Fantasy Award for best novel,
and both her fourth Hugo Award and second Nebula Award were for "Paladin of Souls".

 In 2011 she was awarded the Skylark Award.

 In 2013 she was awarded the Forry Award.

 In 2017 she won a Hugo Award for Best Series, for the Vorkosigan Saga.
</item 20>
=== END ITEM id=d86c59c8850ce1be ===
