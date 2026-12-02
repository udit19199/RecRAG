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

=== ITEM id=15683709af5f654d ===
Gold sentences and facts:
Sentence 0: Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ; sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
  Fact 0.0: Lynne is the eldest of the Slater sisters.
  Fact 0.1: Lynne arrives in Albert Square in 2000.
  Fact 0.2: Lynne arrives in Albert Square with her family.
  Fact 0.3: Lynne's father is Charlie, played by Derek Martin.
  Fact 0.4: Lynne's sister Kat is played by Jessie Wallace.
  Fact 0.5: Lynne's sister Little Mo is played by Kacey Ainsworth.
  Fact 0.6: Lynne's sister Zoe is played by Michelle Ryan.
  Fact 0.7: Lynne's grandmother is Mo, played by Laila Morse.
  Fact 0.8: Unlike Little Mo and Zoe, Lynne is aware that Zoe is in fact Kat's daughter.
  Fact 0.9: Lynne helps keep the family secret that Zoe is Kat's daughter until Kat reveals the truth to Zoe.

Retrieved items:
<item 1>
Slasher (TV series)
When Keira wakes up she sees Peter hanging . She also finds a letter Peter wrote to Talvinder 's parents , confessing to the crime , trying to give them closure
. Admitting that Owen was innocent , they laid the crime on him . Skip ahead a bit : Keira is safe , back home . She meets with Dawn , who 's preparing to turn
herself in to the police , to atone for her terrible sins . From a distance , Judith watches them , still followed by the haunting ghost of her son . Neither of
them have forgotten Dawn , they 'll wait until she 's free . Development and production ( edit ) Aaron Martin was inspired to write Slasher after his work on
the first season of the medical series Saving Hope , including his writing of two Hope episodes where , in his words , `` people got chopped up . '' Martin
would write the first episode of Slasher as a spec script , with two intentions for doing so : To offer it to prospective studios , and to show a writing style
that was different from his previous work ( e.g. Saving Hope , Degrassi : The Next Generation , Being Erica ) .
</item 1>

<item 2>
Lynne Hobbs
Unsourced material may be challenged and removed . ( March 2011 ) ( Learn how and when to remove this template message ) Lynne Hobbs EastEnders character
Portrayed by Elaine Lordan Duration 2000 -- 2004 First appearance Episode 2003 18 September 2000 ( 2000 - 09 - 18 ) Last appearance Episode 2756 2 July 2004 (
2004 - 07 - 02 ) Created by Tony Jordan Introduced by John Yorke Spin - off appearances Slaters in Detention ( 2003 ) Classification Former ; regular Profile
Other names Lynne Slater Occupation Café worker ( show ) Family Father Charlie Slater Mother Viv Slater Sisters Kat Slater Little Mo Mitchell Belinda Peacock
Husband Garry Hobbs ( 2001 -- 2004 ) Daughters Vivienne Hobbs Grandmothers Mo Harris Uncles Harry Slater Nephews Freddie Mitchell Nieces Zoe Slater Lynne Hobbs
( also Slater ) is a fictional character from the BBC soap opera EastEnders , played by Elaine Lordan from September 2000 to July 2004 .
</item 2>

<item 3>
Slasher (TV series)
She sets out to find how and why the slayings are occurring . Creator Aaron Martin has described Sarah as more of a Nancy Drew type than that of a classic ``
final girl '' commonly found in horror films . Brandon Jay McLaren as Dylan Bennett , Sarah 's husband and editor - in - chief of the local newspaper , the
Waterbury Bulletin . Steve Byers as Cam Henry , a member of Waterbury 's police force . Patrick Garrow as Tom Winston , the original Executioner who murdered
Sarah 's parents in 1988 and who advises Sarah on the new Executioner 's murders in the present day . Dean McDermott as Iain Vaughn , Waterbury 's police chief
. Christopher Jacot as Robin Turner , who , after the death of his husband , Justin , must deal with the business mess he left behind . Wendy Crewson as Brenda
Merrit , Sarah 's maternal grandmother , who returns to Waterbury to look after Sarah and Dylan . Recurring ( edit ) Jessica Sipos as June Henry , Cam 's wife ,
who works as an EMT and shows jealousy over Cam 's relationship to Sarah .
</item 3>

<item 4>
Slasher (TV series)
5 years ago , when Talvinder is discovered to be still alive , she apologizes to Susan and begs for her help while Dawn demands to know what to do next , so
Susan panics and runs away . In the present , Susan is dragged by her hair by the parka - clad person to a spot where her eyes are gouged out with a broken pipe
and her neck is snapped . Juliet is shocked awake when she discovers Wren in her room , though he had come to stand watch over her through the night . Mark and
Kiera discover Susan 's body . Two years ago , when Andi tried to talk to Susan , Susan says that the reason she seems so together is that she pretends that
Talvinder 's death never happened , dismissing Andi 's concerns about living with the consequences as ' some of us have more to regret than others ' . 11 ``
Saint Sebastian '' Felipe Rodriguez James Hurst October 17 , 2017 ( 2017 - 10 - 17 ) Three years ago , Antoine , Renee and her girlfriend are going home after a
night out .
</item 4>

<item 5>
Lynne Hobbs
2000 -- 2004 ( edit ) Lynne is in a relationship with hapless mechanic Garry Hobbs ( Ricky Groves ) and spends much of her time despairing over Garry 's
inability to fully commit to their relationship . All Lynne really wants is to marry Garry , settle down and raise a family but while Garry loves Lynne , he is
reluctant to lose his `` bachelor status '' and he spends much of his time dodging Lynne 's ' hints ' about marriage . However , Lynne ( and the rest of the
Slaters ) wear Garry down and the two eventually get engaged . Lynne works in Ian Beale 's ( Adam Woodyatt ) café and often clashes with co-worker , Janine
Butcher ( Charlie Brooks ) , who regularly slacks off work and flirts with Garry to irritate her . This culminates in Lynne eventually getting Janine fired and
the two become enemies thereafter . In 2001 , Lynne becomes friends with womanising club owner Beppe di Marco ( Michael Greco ) and she often babysits his son ,
Joe ( Jake Kyprianou ) .
</item 5>

<item 6>
Slasher (TV series)
Cast and characters ( edit ) Recurring cast members ( edit ) Actor Character per season The Executioner Guilty Party Katie McGrath Sarah Bennett Does not appear
Brandon Jay McLaren Dylan Bennett Does not appear Steve Byers Cam Henry Does not appear Patrick Garrow Tom Winston Does not appear Dean McDermott Iain Vaughn
Alan Haight Christopher Jacot Robin Turner Antoine Wendy Crewson Brenda Merrit Does not appear Leslie Hope Does not appear Judith Berry Lovell Adams - Gray Does
not appear Peter Broome Paula Brancati Jana Singer Dawn Duguin Jim Watson Young Alan Henry Noah Jenkins Paulino Nunes Does not appear Mark Rankin Ty Olsson Does
not appear Benny Ironside Joanne Vannicola Debbie Renée Sebastian Pigott Does not appear Owen `` Wren '' Turnbull Madison Cheeatow Does not appear Keira Melinda
Shankar Does not appear Talvinder Gill Kaitlyn Leeb Does not appear Susan Lam Rebecca Liddiard Does not appear Andi Criss Jefferson Brown Trent McBride Gene
Season 1 : the Executioner ( edit ) Main ( edit ) Katie McGrath as Sarah Bennett . An artist , Sarah returns with her husband to Waterbury , where she becomes
proprietor of her own art gallery .
</item 6>

<item 7>
Lynne Hobbs
Lynne is a fierce judge of right and wrong , although she is not always able to practise what she preaches . She has a turbulent relationship with husband Garry
( Ricky Groves ) , but despite her complaints about him , it ends up being Lynne 's adultery that puts their relationship in jeopardy long before Garry strays .
Contents ( hide ) 1 Storylines 1.1 Backstory 1.2 2000 -- 2004 2 Creation and development 3 In popular culture 4 References 5 External links Storylines ( edit )
Backstory ( edit ) Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ;
sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne
is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
</item 7>

<item 8>
Lynne Hobbs
Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe Wicks Kevin Wicks Lorraine Wicks Simon Wicks Debbie Wilkins Cindy Williams
James Willmott - Brown Willy May Wright Lists of characters By year : 1985 1986 2017 2018 Others : Flaherty family Dickens Hill inmates The Banned band members
Characters from spin - offs Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lynne_Hobbs&oldid=838104750 '' Categories : EastEnders characters
Fictional characters introduced in 2000 Female characters in television Hidden categories : Articles needing additional references from March 2011 All articles
needing additional references All articles with unsourced statements Articles with unsourced statements from January 2011 Use dmy dates from March 2011 Talk
Contents About Wikipedia Gaeilge Edit links This page was last edited on 24 April 2018 , at 23 : 33 . About Wikipedia
</item 8>

<item 9>
Dancing on Ice
Cousins was absent for weeks 6 and 7 due to commentating the 2014 Winter Olympics , so former judge Nicky Slater returned in his place and Barber was temporary
head judge . Celebrity Original series Professional partner Status Jorgie Porter Series 7 -- 2nd Sylvain Longchambon Eliminated 1st Joe Pasquale Series 8 -- 7th
Robin Johnstone Eliminated 2nd David Seaman Series 1 -- 4th Frankie Poultney Eliminated 3rd Gary Lucy Series 5 -- 2nd Katie Stainsby Eliminated 4th Todd Carty
Series 4 -- 9th Alexandra Schauman Eliminated 5th Zaraah Abrahams Series 3 -- 3rd Andrew Buchanan Eliminated 6th Bonnie Langford Series 1 -- 3rd Andrei Lipanov
Eliminated 7th Gareth Gates Series 3 -- 4th Brianne Delcourt Eliminated 8th Suzanne Shaw Series 3 -- 1st Matt Evers Eliminated 9th Kyran Bracken Series 2 -- 1st
Nina Ulanova Eliminated 10th Sam Attwater Series 6 -- 1st
</item 9>

<item 10>
Slasher (TV series)
Kaitlyn Leeb as Susan Lam : A mother and wife , once Andi and Dawn 's friend , the third to die in the present . 5 years ago , when Talvinder was the newest
camp counselor , she was distrustful of her , believing her to be a bad person . After rejecting her attempt at seduction and telling her that she saw right
through her , Talvinder trashed the camp carnival booth they had been working on and accused Susan of doing it , setting Dawn against her . Angry , Susan showed
Andi that Talvinder was a faker by taking her to where she and Peter were having sex in the woods , promising the distraught Andi that she would figure out a
way to make Talvinder pay . She was the one to come up with the trial idea that went bad when Talvinder was hurt and thought to be dead , panicking when
Talvinder was found to be dead and she ran away , claiming no wrong doing occurred .
</item 10>

<item 11>
Dancing on Ice
A Danniella Westbrook N / A Charlene Tilton N / A Mark Hanretty N / A Nadia Sawalha Rosemary Conley Oona King Injured Donna Air Jodeyne Higgins N / A Johnson
Beharry Chico N / A Florentine Houdinière N / A Donal MacIntyre N / A Marika Humphreys Sean Wilson N / A Ale Izquierdo N / A Max Evans Robin Johnstone N / A
Gareth Thomas Joe Pasquale N / A Melanie Lambert N / A Kyran Bracken Michael Underwood Michael Underwood Mikey Graham N / A Melody Le Moal N / A Lemar Kristina
Lenko Stefan Booth Stephen Gately Greg Rusedski Graeme Le Saux N / A Andrei Lipanov N / A Clare Buckfield Natalie Pinkham Gemma Bissix Sinitta N / A Heidi Range
N / A Bonnie Langford N / A Susie Lipanova N / A Steve Backley Todd Carty Jeremy Sheffield N / A Sylvain Longchambon N / A Jennifer Metcalfe Injured Samia
Ghadie Jorgie Porter Stephanie Waring Brandee Malto N / A Antony Cotton Sergey Malyshev
</item 11>

<item 12>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 12>

<item 13>
Slasher (TV series)
Mark Ghanimé as Justin Faysal , who with husband Robin purchased several properties in Waterbury , including the storefront location that serves as Sarah 's art
gallery . Dylan Taylor as Bryan Ingram , Sarah 's father Alysa King as Rachel Ingram , Sarah 's mother Victoria Snow as Sonja Edwards , Brenda 's former
childhood friend and her intended victim in a prom night 1968 incident . Hannah Endicott - Douglas as Ariel Peterson , Heather 's missing daughter Shawn Ahmed
as Sharma , an officer in Waterbury 's police force Booth Savage as Ronald Edwards , the Mayor of Waterbury Susannah Hoffman as Marjorie Travers , a prostitute
and drug addict Season 2 : Guilty Party ( edit ) Leslie Hope as Judith Berry Lovell Adams - Gray as Peter Broome Jim Watson as Noah Jenkins Christopher Jacot as
Antoine Paulino Nunes as Mark Rankin Ty Olsson as Glenn Morgan / Benny Ironside : A former prisoner , and the sixth to die in the present . A year ago , Benny
was serving time in prison when he met a new inmate with whom he entered into a romantic relationship .
</item 13>

<item 14>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 14>

<item 15>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 15>

<item 16>
Lynne Hobbs
links ( edit ) Lynne Hobbs at BBC Online EastEnders characters Present and future characters Kathy Beale Sharon Watts Ian Beale Dot Cotton Martin Fowler Phil
Mitchell Sonia Fowler Robbie Jackson Mel Owen Billy Mitchell Mo Harris Kat Slater Patrick Trueman Louise Mitchell Bobby Beale Stacey Slater Jean Slater Honey
Mitchell Denise Fox Max Branning Janet Mitchell Shirley Carter Jay Brown Rainie Cross Masood Ahmed Jack Branning Whitney Dean Tiffany Butcher Kim Fox Cora Cross
Tina Carter Linda Carter Mick Carter Charlie Cotton ( hide ) Past characters AJ Ahmed Della Alexander Johnny Allen Ruby Allen Aunt Sal Tom Banks Geoff Barnes
Clare Bates Debbie Bates Laurie Bates Nigel Bates Cindy Beale Jane Beale Laura Beale Lou Beale Lucy Beale Pete Beale Peter Beale Steven Beale Polly Becker Adam
Best Manda Best Abi Branning Alice Branning April Branning Bradley Branning Derek Branning Jim Branning Lauren Branning Suzy Branning Tanya Branning Aidan
Brosnan Diane Butcher Frank Butcher Janine Butcher Liam Butcher Mo Butcher Pat Butcher Ricky Butcher Kelvin Carpenter Tony Carpenter Nancy Carter Stan Carter
Zsa Zsa Carter Lorna Cartwright Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986
</item 16>

<item 17>
Lynne Hobbs
Lordan was cast in the role of Lynne after the character was developed at an improvisation session for thirty actors and actresses earlier in the year . The
character was described as `` feisty '' , `` a loud mouth '' and `` lazy '' . On 15 December 2003 , it was announced that Lynne would be departing the following
year . The decision was a mutual decision between Lordan and show producers and Lynne departed in July 2004 . In popular culture ( edit ) The character of Lynne
Hobbs has been spoofed in the cartoon sketch show 2DTV . Also , impressionist Alistair McGowan has impersonated Lynne working in the cafe , in his comedy show ,
The Big Impression . References ( edit ) ^ Jump up to : `` Seven move in to Albert Square '' . BBC News Online . BBC Online . 30 August 2000 . Retrieved 7
September 2010 . Jump up ^ http://news.bbc.co.uk/1/hi/entertainment/tv_and_radio/3321345.stm External links ( edit ) Lynne Hobbs at BBC Online EastEnders
characters Present and future characters Kathy
</item 17>

<item 18>
Lynne Hobbs
In 2003 , another affair jeopardises Lynne 's marriage , but this time it is Garry who strays . Garry has drunken sex with Laura Beale ( Hannah Waterman ) and
she gets pregnant . Laura 's husband , Ian , reveals to her that he has had a vasectomy so the baby can not be his and throws her out so she turns to Garry for
support , thinking he is her baby 's father . Lynne has been trying for a baby and struggles to forgive Garry for having a baby with another woman , throwing
him out so he moves in with Laura to support her during her pregnancy . Lynne finally comes round and forgives Garry after she gets jealous when he has sex with
Lynne 's sister , Belinda Peacock ( Leanne Lakey ) . Lynne and Garry reconcile and in 2004 , Lynne becomes pregnant and a scan confirms that she is expecting a
girl , that they plan to name her Vivienne after Lynne 's late mother , Viv ( April Martin ) . However , disaster strikes when a fairground ride collapses in
Albert Square and Lynne is trapped under the debris .
</item 18>

<item 19>
Lynne Hobbs
In January 2016 , Lynne attends Charlie 's funeral off - screen . Creation and development ( edit ) In 2000 , EastEnders ' executive producer John Yorke decided
to introduce the `` classic '' Slater family . He felt the show needed to go back to its roots and bring back some traditional values . BBC 's head of drama ,
Mal Young commented , `` We do not have enough solid families in the soap , there were a lot of fractured families and people who were alone . '' The family
were created as a replacement for the di Marco family , who were axed by Yorke . The family consisted of , grandmother Mo Harris ( Laila Morse ) , father
Charlie ( Derek Martin ) , his four children , Lynne ( Elaine Lordan ) , Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) , Zoe ( Michelle Ryan ) , as
well as Lynne 's boyfriend Garry Hobbs ( Ricky Groves ) . It later transpired that Kat was the mother of Zoe , after being raped by her uncle Harry Slater (
Michael Elphick ) .
</item 19>

<item 20>
Lynne Hobbs
Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie McFarlane Poppy Meadow Darren Miller Demi Miller Keith Miller Mickey Miller Rosie Miller Rob Minter
Archie Mitchell Ben Mitchell Danny Mitchell Glenda Mitchell Grant Mitchell Jamie Mitchell Kate Mitchell Little Mo Mitchell Peggy Mitchell Ronnie Mitchell Roxy
Mitchell Sam Mitchell Tiffany Mitchell Vinnie Monks Alfie Moon Anthony Moon Danny Moon Eddie Moon Jake Moon Michael Moon Nana Moon Spencer Moon Tyler Moon
Trevor Morgan Rod Norman Andy O'Brien Mercy Olubunmi Ali Osman Mehmet Osman Sue Osman Steve Owen Annie Palmer George Palmer Lola Pearce Minty Peterson Frankie
Pierre Paul Priestly Irene Raymond Louise Raymond Simon Raymond Terry Raymond Dennis Rickman Binnie Roberts Roly Willy Roper Matthew Rose Colin Russell Mandy
Salter Trevor Short Lydia Simmonds Ethel Skinner Charlie Slater Sean Slater Zoe Slater Leon Small Babe Smith Gus Smith Mary Smith Dan Sullivan Gavin Sullivan
Dawn Swann Celestine and Etta Tavernier Clyde Tavernier Hattie Tavernier Jules Tavernier Kelly Taylor Heather Trott Anthony Trueman Paul Trueman Yolande Trueman
Owen Turner Angie Watts Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe
</item 20>
=== END ITEM id=15683709af5f654d ===

=== ITEM id=23713cc7e0b1ecb1 ===
Gold sentences and facts:
Sentence 0: The Walking Dead Cover of The Walking Dead No. 1 . Art by Tony Moore . Publication information Publisher Image Comics Schedule Monthly Format Ongoing series Genre Post-apocalyptic Publication date October 2003 -- present No. of issues 178 Creative team Created by Robert Kirkman Tony Moore Written by Robert Kirkman Artist ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Penciller ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Inker ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Stefano Gaudiano ( # 115 -- present ) Letterer ( s ) Robert Kirkman ( # 1 -- 19 ) Rus Wooton ( # 20 -- present ) Colorist ( s ) Tony Moore ( # 1 -- 5 ) Cliff Rathburn ( # 6 -- present ) Editor ( s ) Aubrey Sitterson ( # 55 -- 70 ) Sina Grace ( # 67 -- 96 ) Sean Mackiewicz ( # 97 -- present )
  Fact 0.0: The Walking Dead No. 1 has a cover with art by Tony Moore.
  Fact 0.1: The Walking Dead is published by Image Comics.
  Fact 0.2: The Walking Dead has a monthly publication schedule.
  Fact 0.3: The Walking Dead is an ongoing series.
  Fact 0.4: The Walking Dead is a post-apocalyptic comic.
  Fact 0.5: The Walking Dead was published from October 2003 to the present.
  Fact 0.6: The Walking Dead has 178 issues.
  Fact 0.7: The Walking Dead was created by Robert Kirkman and Tony Moore.
  Fact 0.8: Robert Kirkman wrote The Walking Dead.
  Fact 0.9: Tony Moore was the artist for issues 1 to 6 of The Walking Dead.
  Fact 0.10: Charlie Adlard was the artist from issue 7 of The Walking Dead to the present.
  Fact 0.11: Tony Moore was the penciller for issues 1 to 6 of The Walking Dead.
  Fact 0.12: Charlie Adlard was the penciller from issue 7 of The Walking Dead to the present.
  Fact 0.13: Tony Moore was the inker for issues 1 to 6 of The Walking Dead.
  Fact 0.14: Charlie Adlard was the inker from issue 7 of The Walking Dead to the present.
  Fact 0.15: Stefano Gaudiano was an inker of The Walking Dead from issue 115 to the present.
  Fact 0.16: Robert Kirkman was the letterer of The Walking Dead for issues 1 to 19.
  Fact 0.17: Rus Wooton was the letterer of The Walking Dead from issue 20 to the present.
  Fact 0.18: Tony Moore was the colorist of The Walking Dead for issues 1 to 5.
  Fact 0.19: Cliff Rathburn was the colorist of The Walking Dead from issue 6 to the present.
  Fact 0.20: Aubrey Sitterson was an editor of The Walking Dead for issues 55 to 70.
  Fact 0.21: Sina Grace was an editor of The Walking Dead for issues 67 to 96.
  Fact 0.22: Sean Mackiewicz was an editor of The Walking Dead from issue 97 to the present.
Sentence 1: The Walking Dead debuted in 2003 , published by Image Comics , with art by Tony Moore for the first six issues and Cliff Rathburn shading the art after issue five . Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the first four trade paperbacks . The remainder were done by Adlard .
  Fact 1.0: The Walking Dead debuted in 2003.
  Fact 1.1: The Walking Dead was published by Image Comics.
  Fact 1.2: Tony Moore did the art for the first six issues of The Walking Dead.
  Fact 1.3: Cliff Rathburn shaded the art of The Walking Dead after issue five.
  Fact 1.4: Charlie Adlard took over as artist of The Walking Dead on issue 7.
  Fact 1.5: Robert Kirkman approached Charlie Adlard before Adlard took over as artist on issue 7.
  Fact 1.6: Tony Moore did the cover art for the first twenty-four issues of The Walking Dead.
  Fact 1.7: Tony Moore did the cover art for the first four trade paperbacks of The Walking Dead.
  Fact 1.8: Charlie Adlard did the remainder of the cover art of The Walking Dead.

Retrieved items:
<item 1>
The Walking Dead (comic book)
2005 Collects # 1 -- 24 The Walking Dead : Volume 2 Deluxe HC 1 - 60706 - 029 - 9 February 17 , 2009 Collects # 25 -- 48 The Walking Dead : Volume 3 Deluxe HC 1
- 60706 - 330 - 1 February 2 , 2011 Collects # 49 -- 72 The Walking Dead : Volume 4 Deluxe HC 1 - 60706 - 616 - 5 December 12 , 2012 Collects # 73 -- 96 The
Walking Dead : Volume 5 Deluxe HC 1 - 63215 - 042 - 5 November 19 , 2014 Collects # 97 -- 120 The Walking Dead : Volume 6 Deluxe HC 1 - 63215 - 521 - 4 December
2 , 2015 Collects # 121 -- 144 The Walking Dead : Volume 7 Deluxe HC 1 - 53430 - 335 - 9 November 7 , 2017 Collects # 145 -- 168 Compendium editions ( edit )
Softcover compendium editions collect 48 comic issues each .
</item 1>

<item 2>
The Walking Dead (comic book)
12 : Life Among Them 1 - 60706 - 254 - 2 August 3 , 2010 The Walking Dead # 67 -- 72 November 2009 -- May 2010 The Walking Dead Vol. 13 : Too Far Gone 1 - 60706
- 329 - 8 November 23 , 2010 The Walking Dead # 73 -- 78 June 2010 -- October 2010 7 The Walking Dead Vol. 14 : No Way Out 1 - 60706 - 392 - 1 June 22 , 2011
The Walking Dead # 79 -- 84 November 2010 -- April 2011 The Walking Dead Vol. 15 : We Find Ourselves 1 - 60706 - 440 - 5 December 27 , 2011 The Walking Dead #
85 -- 90 May 2011 -- October 2011 8 The Walking Dead Vol. 16 : A Larger World 1 - 60706 - 559 - 2 June 6 , 2012 The Walking Dead # 91 -- 96 November 2011 --
April 2012 The Walking Dead Vol.
</item 2>

<item 3>
The Walking Dead (comic book)
2017 Jay Bonansinga Collected editions ( edit ) The series has so far been assembled into the following collections : Trade paperbacks ( edit ) The trade
paperbacks collect story arcs of six issues each , but contain only the story and none of the original cover art from the comics . Each paperback follows the
convention of having a three - word title . The zombies in the cover art for each paperback form part of a larger image if placed end to end . Each story arc is
re-released in hardcover books containing two , omnibus editions containing four , and compendiums containing eight story arcs . Title ISBN Release Date
Collected Material Issues Published Hardcover Book Number Omnibus Number Compendium Number The Walking Dead Vol. 1 : Days Gone Bye 1 - 58240 - 358 - 9 May 12 ,
2004 The Walking Dead # 1 -- 6 October 2003 -- March 2004 The Walking Dead Vol.
</item 3>

<item 4>
The Walking Dead is an ongoing black-and-white Image Comics series created by Robert Kirkman and Tony Moore, debuting in 2003. It follows Kentucky deputy Rick
Grimes, who awakens from a coma to find a zombie apocalypse and joins survivors, eventually becoming a community leader. Moore illustrated issues 1–6; Charlie
Adlard took over from issue 7. The series won Eisner Awards in 2007 and 2010 and inspired AMC’s television adaptations, video games,
</item 4>

<item 5>
The Walking Dead (comic book)
7 : The Calm Before 1 - 58240 - 828 - 9 September 26 , 2007 The Walking Dead # 37 -- 42 April 2007 -- September 2007 The Walking Dead Vol. 8 : Made To Suffer 1
- 58240 - 883 - 1 June 25 , 2008 The Walking Dead # 43 -- 48 October 2007 -- April 2008 The Walking Dead Vol. 9 : Here We Remain 1 - 60706 - 022 - 1 January 21
, 2009 The Walking Dead # 49 -- 54 May 2008 -- November 2008 5 The Walking Dead Vol. 10 : What We Become 1 - 60706 - 075 - 2 August 12 , 2009 The Walking Dead #
55 -- 60 November 2008 -- April 2009 The Walking Dead Vol. 11 : Fear The Hunters 1 - 60706 - 122 - 8 January 6 , 2010 The Walking Dead # 61 -- 66 May 2009 --
October 2009 6 The Walking Dead Vol.
</item 5>

<item 6>
The Walking Dead (comic book)
Title ISBN Release Date Author ( s ) The Walking Dead : Rise of the Governor 9780312547738 October 11 , 2011 Kirkman and Jay Bonansinga The Walking Dead : The
Road to Woodbury 9780312547745 October 16 , 2012 Kirkman and Jay Bonansinga The Walking Dead : The Fall of the Governor Part One 9781250020642 October 8 , 2013
Kirkman and Jay Bonansinga The Walking Dead : The Fall of the Governor Part Two 9781447266822 March 13 , 2014 Kirkman and Jay Bonansinga Robert Kirkman 's The
Walking Dead : Descent 9781250057174 October 14 , 2014 Jay Bonansinga Robert Kirkman 's The Walking Dead : Invasion 9781250058508 October 6 , 2015 Jay
Bonansinga Robert Kirkman 's The Walking Dead : Search and Destroy 9781250058515 October 18 , 2016 Jay Bonansinga Robert Kirkman 's The Walking Dead : Return to
Woodbury 9781250058522 October 17 ,
</item 6>

<item 7>
The Walking Dead (comic book)
25 : No Turning Back 1 - 63215 - 659 - 8 April 5 , 2016 The Walking Dead # 145 -- 150 August 2015 -- January 2016 13 7 The Walking Dead Vol. 26 : Call To Arms 1
- 63215 - 917 - 1 September 14 , 2016 The Walking Dead # 151 -- 156 February 2016 -- July 2016 The Walking Dead Vol. 27 : The Whisperer War 1 - 53430 - 052 - X
March 7 , 2017 The Walking Dead # 157 -- 162 August 2016 -- January 2017 14 The Walking Dead Vol. 28 : A Certain Doom 1 - 53430 - 244 - 1 October 3 , 2017 The
Walking Dead # 163 -- 168 February 2017 -- June 2017 The Walking Dead Vol.
</item 7>

<item 8>
The Walking Dead (comic book)
Contents ( hide ) 1 Publication history 2 Story arcs 3 Specials 4 List of characters 4.1 The undead / reanimated 5 Reception 6 Other media 6.1 Television
adaptations 6.2 Animation comic 6.3 The Walking Dead : The Game 6.4 The Walking Dead : All Out War 6.5 Novels 7 Collected editions 7.1 Trade paperbacks 7.2
Hardcovers 7.3 Omnibus editions 7.4 Compendium editions 7.5 Other publications 8 References 8.1 Comic books 9 External links Publication history ( edit ) The
original pitch by Kirkman and Moore was for a followup to George A. Romero 's Night of the Living Dead , with the series taking place in the 1960s . Image
Comics co-founder Jim Valentino suggested using an original concept instead so the creators would own the property outright . The revised pitch became The
Walking Dead . The Walking Dead debuted in 2003 , published by Image Comics , with art by Tony Moore for the first six issues and Cliff Rathburn shading the art
after issue five .
</item 8>

<item 9>
The Walking Dead (comic book)
The Walking Dead ( comic book ) - Wikipedia The Walking Dead ( comic book ) Jump to : navigation , search The Walking Dead Cover of The Walking Dead No. 1 . Art
by Tony Moore . Publication information Publisher Image Comics Schedule Monthly Format Ongoing series Genre Post-apocalyptic Publication date October 2003 --
present No.
</item 9>

<item 10>
The Walking Dead (comic book)
, TFTS , February 18 , 2011 Jump up ^ `` Robert Kirkman on ' Walking Dead ' season two : ' You have n't seen anything yet ' '' . Entertainment Weekly .
Retrieved October 24 , 2014 . Jump up ^ `` The Walking Dead Volume 29 '' . Amazon.com . Jump up ^ `` The Walking Dead Hardcover Compendium 1 ( Red Foil Version
) '' . The Walking Dead & Skybound Shop . Skybound . Jump up ^ `` The Walking Dead Hardcover Compendium 2 ( Gold Foil Version ) '' . The Walking Dead & Skybound
Shop . Skybound . Archived from the original on December 9 , 2014 . Jump up ^ Skybound . `` The Walking Dead Hardcover Compendium 3 ( Gold Foil Version ) '' .
Skybound . Retrieved 2016 - 09 - 14 . Comic books ( edit ) Kirkman , Robert ( w ) , Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) .
</item 10>

<item 11>
The Walking Dead (comic book)
29 : Lines We Cross 1 - 53430 - 497 - 5 March 13 , 2018 The Walking Dead # 169 -- 174 July 2017 -- December 2017 15 8 Hardcovers ( edit ) All hardcovers contain
the contents of the comics , including the covers , and in some cases bonus material . The books ' trim size is larger than the paperbacks . Each hardcover
contains two story arcs from the series . Signed versions of the books are available , each limited to 310 pieces . Title ISBN Release Date Collected Material
Cover Character The Walking Dead : Book One 978 - 1582406190 July 19 , 2006 The Walking Dead # 1 -- 12 Rick The Walking Dead : Book Two 978 - 1582406985 March 7
, 2007 The Walking Dead # 13 -- 24 Michonne The Walking Dead : Book Three 978 - 1582408255 December 19 , 2007 The Walking Dead # 25 -- 36 The Governor The
Walking Dead : Book Four 978 - 1607060000 October 29 ,
</item 11>

<item 12>
The Walking Dead (comic book)
17 : Something To Fear 1 - 60706 - 615 - 7 November 21 , 2012 The Walking Dead # 97 -- 102 May 2012 -- September 2012 9 5 The Walking Dead Vol. 18 : What Comes
After 1 - 60706 - 687 - 4 June 18 , 2013 The Walking Dead # 103 -- 108 October 2012 -- March 2013 The Walking Dead Vol. 19 : March To War 1 - 60706 - 818 - 4
November 13 , 2013 The Walking Dead # 109 -- 114 April 2013 -- September 2013 10 The Walking Dead Vol. 20 : All Out War ( Part One ) 1 - 60706 - 882 - 6 March
11 , 2014 The Walking Dead # 115 -- 120 October 2013 -- January 2014 The Walking Dead Vol.
</item 12>

<item 13>
The Walking Dead (comic book)
The Walking Dead v1 : Days Gone Bye , 1 : 1 - 26 ( October 8 , 2003 ) , 1071 N. Batavia St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w )
, Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead v1 : Days Gone Bye , 2 : 1 - 26 ( November 12 , 2003 ) , 1071 N. Batavia
St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead
v1 : Days Gone Bye , 3 : 1 - 24 ( December 10 , 2003 ) , 1071 N. Batavia St.
</item 13>

<item 14>
The Walking Dead (comic book)
2008 The Walking Dead # 37 -- 48 Lori and Judith The Walking Dead : Book Five 978 - 1607061717 May 5 , 2010 The Walking Dead # 49 -- 60 Abraham The Walking Dead
: Book Six 978 - 1607063278 October 26 , 2010 The Walking Dead # 61 -- 72 Carl The Walking Dead : Book Seven 978 - 1607064398 October 18 , 2011 The Walking Dead
# 73 -- 84 Rick The Walking Dead : Book Eight 978 - 1607065937 September 26 , 2012 The Walking Dead # 85 -- 96 Andrea The Walking Dead : Book Nine 978 -
1607067986 September 17 , 2013 The Walking Dead # 97 -- 108 Negan The Walking Dead : Book Ten 978 - 1632150349 September 3 , 2014 The Walking Dead # 109 -- 120
Ezekiel The Walking Dead : Book Eleven 978 - 1632152718 February 25 ,
</item 14>

<item 15>
The Walking Dead (comic book)
It focuses on Rick Grimes , a Kentucky deputy who is shot in the line of duty and awakens from a coma in a zombie apocalypse that has resulted in a state - wide
quarantine . After joining with other survivors , including his loved ones , he gradually takes on the role of leader of a community as it struggles to survive
the zombie apocalypse . First issued in 2003 by publisher Image Comics , the comic is written by Kirkman with art by Moore ( issues No. 1 -- 6 ) and Charlie
Adlard ( issue No. 7 onward ) . Moore continued to do the covers through issue No. 24 . The Walking Dead received the 2007 and 2010 Eisner Award for Best
Continuing Series at San Diego Comic - Con International . The series was adapted into the AMC television series The Walking Dead , which premiered in 2010 .
The television program loosely follows the storyline of the comic book .
</item 15>

<item 16>
The Walking Dead (comic book)
Wetpaint.com. 2014 - 10 - 08 . Retrieved 2015 - 09 - 01 . Jump up ^ Slezak , Michael ( July 10 , 2015 ) . `` Fear the Walking Dead Trailer Is Finally Here ! (
And So 's the Premiere Date ! ) '' . TVLine . Retrieved July 10 , 2015 . Jump up ^ Ausiello , Michael ( March 9 , 2015 ) . `` AMC 's Walking Dead Spinoff Snags
Two - Season Order , Premiere Date '' . TVLine . Retrieved March 9 , 2015 . Jump up ^ `` More Walking Dead Goodness : Robert Kirkman Tours the Set , Motion
Comic , and a Contest ! '' . Dread Central . Jump up ^ Schram , Kevin . `` The Walking Dead Video Game Coming From Telltale Games ( Adventure Game Makers
Announce Zombie Adventure Game , Have Big Day Today In All ) '' Archived March 18 , 2012 , at the Wayback Machine.
</item 16>

<item 17>
The Walking Dead (comic book)
2015 The Walking Dead # 121 -- 132 Paul `` Jesus '' Monroe The Walking Dead : Book Twelve 978 - 1632154514 September 30 , 2015 The Walking Dead # 133 -- 144
Rick The Walking Dead : Book Thirteen 978 - 1632159168 October 5 , 2016 The Walking Dead # 145 -- 156 Alpha The Walking Dead : Book Fourteen 978 - 1534303294
October 11 , 2017 The Walking Dead # 157 -- 168 Dwight Omnibus editions ( edit ) Limited omnibus editions collect 24 issues in a slipcase with several extras .
The first volume is autographed by Kirkman and Adlard , with 300 copies printed . Subsequent volumes had print runs of 3000 each , along with deluxe limited
editions ( signed by Kirkman / Adlard ) of 300 copies . The Walking Dead Volume 1 Deluxe HC Title ISBN Release Date Collected Material The Walking Dead : Volume
1 Deluxe HC 1 - 58240 - 511 - 5 December 14 ,
</item 17>

<item 18>
The Walking Dead (comic book)
Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the
first four trade paperbacks . The remainder were done by Adlard . When the television series premiered in October 2010 , Image Comics announced The Walking Dead
Weekly . The first 52 issues of the series began to be reprinted on January 5 , 2011 , with one issue per week for a year . The series is periodically
re-published in trade paperbacks which contain six issues each , hardcover books with twelve issues and occasional bonus material , omnibus editions of twenty -
four issues , and compendium editions of forty - eight issues . Story arcs ( edit ) Volume 1 : Days Gone Bye ( Issues 1 -- 6 ) Rick Grimes , a sheriff 's deputy
from Kentucky , is wounded in the line of duty and emerges from a coma to find the world overrun by the undead . He returns home to find his house ransacked and
his wife and son gone .
</item 18>

<item 19>
The Walking Dead (comic book)
21 : All Out War ( Part Two ) 1 - 63215 - 030 - 1 July 29 , 2014 The Walking Dead # 121 -- 126 February 2014 -- April 2014 11 6 The Walking Dead Vol. 22 : A New
Beginning 1 - 63215 - 041 - 7 November 5 , 2014 The Walking Dead # 127 -- 132 May 2014 -- October 2014 The Walking Dead Vol. 23 : Whispers Into Screams 1 -
63215 - 258 - 4 May 12 , 2015 The Walking Dead # 133 -- 138 October 2014 -- March 2015 12 The Walking Dead Vol. 24 : Life And Death 1 - 63215 - 402 - 1 August
26 , 2015 The Walking Dead # 139 -- 144 March 2015 -- July 2015 The Walking Dead Vol.
</item 19>

<item 20>
The Walking Dead (comic book)
They are also available as limited hardcover editions ( Red Foil Version for Compendium 1 , Gold Foil Version for Compendium 2 , and Gold Foil Version for
Compendium 3 ) . Title ISBN Release Date Collected Material The Walking Dead : Compendium One 1 - 60706 - 076 - 0 May 6 , 2009 Collects # 1 -- 48 The Walking
Dead : Compendium Two 1 - 60706 - 596 - 7 October 3 , 2012 Collects # 49 -- 96 The Walking Dead : Compendium Three 1 - 63215 - 456 - 0 October 13 , 2015
Collects # 97 -- 144 Other publications ( edit ) Several ancillary books and a special edition have also been published : Title ISBN Release Date Description
The Walking Dead Survivors ' Guide 1 - 60706 - 458 - 8 November 1 , 2011 A detailed guide to every character featured in the comics as of its publication The
Walking Dead 100 Project ( hardcover ) 1 - 60706 - 801 - X September 25 ,
</item 20>
=== END ITEM id=23713cc7e0b1ecb1 ===

=== ITEM id=d446e5b5d59c1d91 ===
Gold sentences and facts:
Sentence 0: Liu Ailing (; born June 2, 1967) is a Chinese former footballer who played for the China national team at the 1991, 1995 and 1999 editions of the FIFA Women's World Cup.
  Fact 0.0: Liu Ailing was born on June 2, 1967.
  Fact 0.1: Liu Ailing is a Chinese former footballer.
  Fact 0.2: Liu Ailing played for the China national team at the 1991 FIFA Women's World Cup.
  Fact 0.3: Liu Ailing played for the China national team at the 1995 FIFA Women's World Cup.
  Fact 0.4: Liu Ailing played for the China national team at the 1999 FIFA Women's World Cup.
Sentence 1: The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of "Fédération Internationale de Football Association" (FIFA), the sport's global governing body.
  Fact 1.0: The FIFA Women's World Cup is an international football competition.
  Fact 1.1: The FIFA Women's World Cup is contested by the senior women's national teams of the members of FIFA.
  Fact 1.2: FIFA stands for Fédération Internationale de Football Association.
  Fact 1.3: FIFA is the sport's global governing body.

Retrieved items:
<item 1>
1977 Italian Open (tennis)
The 1977 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the Colgate-Palmolive Grand Prix circuit while the women's tournament was part of the Colgate Series.

 The tournament was held from 16 May through 22 May 1977.

 The singles titles were won by eight-seeded Vitas Gerulaitis and fifth-seeded Janet Newberry who earned $21,000 and $6,000 first-prize money respectively.

 Gerulaitis competed despite being contracted to play for the Indiana Loves World Team Tennis (WTT) franchise and was fined $19,000 for failing to play Björn
Borg in the weekend of the final.
</item 1>

<item 2>
Liu Ailing
Liu Ailing (; born June 2, 1967) is a Chinese former footballer who played for the China national team at the 1991, 1995 and 1999 editions of the FIFA Women's
World Cup.

 She won a silver medal at the 1996 Atlanta Olympics and participated at the 2000 Sydney Olympics.

 A playmaking midfielder, she played professional club football in Japan and the United States.
</item 2>

<item 3>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 3>

<item 4>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of "Fédération Internationale
de Football Association" (FIFA), the sport's global governing body.

 The competition has been held every four years since 1991, when the inaugural tournament, then called the Women's World Championship, was held in China.
</item 4>

<item 5>
Geri Donnelly
Geraldine "Geri" Donnelly (born 30 November 1965) is a Canadian former soccer player.

 A midfielder, she represented Canada at the 1995 and 1999 editions of the FIFA Women's World Cup and was named Canadian Player of the Year in 1996 and 1999.

 Donnelly was part of the Canadian squad who won the 1998 CONCACAF Women's Championship.

 She was selected as a member of the Canadian Soccer Hall of Fame in 2014.
</item 5>

<item 6>
EAFF E-1 Football Championship (women)
EAFF E-1 Football Championship is an international football competition in East Asia for national teams of the East Asian Football Federation (EAFF).

 The competition between women's national teams is held alongside men's competition.
</item 6>

<item 7>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 7>

<item 8>
2001 Goodwill Games
The 2001 Goodwill Games was the fifth and final edition of the international multi-sport event.

 The competition was held in Brisbane, Queensland, Australia from 29 August to 9 September 2001.

 A total around 1300 athletes took part in 14 sporting competitions.
</item 8>

<item 9>
Gambia women's national football team
The Gambia women's national football team represents the Gambia in international football competition.

 The team, however, has not competed in a match recognised by FIFA, the sport's international governing body, despite that organised women's football has been
played in the country since 1998.

 The Gambia has two youth teams, an under-17 side that has competed in FIFA U-17 Women's World Cup qualifiers, and an under-19 side that withdrew from regional
qualifiers for an under-19 World Cup.

 The development of a national team faces challenges similar to those across Africa, although the national football association has four staff members focusing
on women's football.
</item 9>

<item 10>
1989 Volvo International – Doubles
Jorge Lozano and Todd Witsken were the defending champions but did not compete that year.
</item 10>

<item 11>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 11>

<item 12>
EAFF E-1 Football Championship
EAFF E-1 Football Championship, known as the East Asian Football Championship from 2003 to 2010, and the EAFF East Asian Cup for the 2013 and 2015 editions, is
a men's international football competition in East Asia for member nations of the East Asian Football Federation (EAFF).

 Before the EAFF was founded in 2002, the Dynasty Cup was held between the East Asian top four teams, and was regarded as the unofficial East Asian
Championship.

 There is a separate competition for both men (first held in 2003) and women (first held in 2005).

 There was also a combined points competition in 2005, where the results of the men's and women's teams are added together (not including qualifiers).
</item 12>

<item 13>
Togo women's national football team
The Togo women's national football team (French: "Équipe du Togo féminine de football" ) represents the Togolese Republic in women's international football
competition since 2006.

 Togo is managed by the Fédération Togolaise de Football (FTF), the governing body of football in Togo.

 The team only played five FIFA-recognised matches, all in 2006.

 Their current manager is Paul Zoungbede.

 Togo's home stadium is the Stade de Kégué, located in Lomé.
</item 13>

<item 14>
Clare Taylor
Clare Elizabeth Taylor MBE (born 22 May 1965) is an English sportswoman, the first woman to have played on a World Cup team in both cricket and football.

 She represented England at both cricket, as a member of the winning World Cup cricket team in 1993, and football (World Cup 1995).

 She was awarded the MBE in the Queen's Birthday Honours in 2000 for her services to women’s sport.

 Taylor attended Moor End High School and still has her name on the athletics records board.
</item 14>

<item 15>
Australia women's national soccer team
The Australian women's national soccer team represents Australia in international women's soccer at the senior level.

 The team is overseen by the governing body for soccer in Australia, Football Federation Australia (FFA), which is currently a member of the Asian Football
Confederation (AFC) and the regional ASEAN Football Federation (AFF) since leaving the Oceania Football Confederation (OFC) in 2006.

 The team's official nickname is the Matildas (from the Australian folk song "Waltzing Matilda"), having been known as the Female Socceroos before 1995.

 The current team manager is Alen Stajcic.
</item 15>

<item 16>
Women's Nordic Football Championship
Women's Nordic Football Championship was an international football competition contested by the women's national football teams of the Nordic countries.

 The tournament was held annually between 1974 and 1982.

 Finland, Denmark and Sweden competed from the start, Norway joined the tournament in 1978.

 Iceland and Faroe Islands did not take part at the competition.
</item 16>

<item 17>
Luan Zhili
Luan Zhili (born 6 January 1973) is a female discus thrower from PR China.

 She finished ninth at the 1997 World Championships and won the 1998 Asian Games, the latter in a personal best throw of 63.43 metres.

 The Chinese, and Asian, record is currently held by Xiao Yanling with 71.68 metres.
</item 17>

<item 18>
The collection surveys football cups, national teams, clubs and collegiate leagues, plus surfing and baseball events and the European Environment Agency.
Highlights include the 92-club English EFL Cup; Trinidad and Tobago’s First Citizens Cup; East Asian men’s and women’s championships; the FIFA Women’s World
Cup; and histories of women’s teams from Gambia, Togo and Australia. It also covers Nordic women’s championships, the 1929–30 Home Championship, Real Sociedad
and its
</item 18>

<item 19>
Women's football at the 2015 Pacific Games
The 2015 Pacific Games women's football tournament was the 4th edition of the Pacific Games women's football tournament.

 The women's football tournament was held in Port Moresby, Papua New Guinea between 6–16 July 2015 as part of the 2015 Pacific Games.

 The tournament was open to full women's national teams (unlike the men's tournament, which was age-restricted).
</item 19>

<item 20>
Cassie Law
Cassandra (Cassie) Law is a former American women's rugby union player and was a member of the 1991 World Cup Championship team and the 1994 Women's World Cup
Team.

 She began her rugby career in 1985 while attending the University of Oregon.

 Post graduation in 1988, she moved to San Francisco, California to begin her federal career with the US Department of Veterans Affairs.

 Her rugby career continued in California playing for the Bay Area SheHawks (BASH) where she competed from 1988 - 1995 winning 3 National Titles.

 During these years, she represented the Pacific Coast Grizzlies territorial team and was selected to join the USA Eagles Women's National Rugby Team competing
from 1990 - 1994.

 Her competitive rugby career as a United States Eagle began at the 1990 World Cup Festival in New Zealand and continued through the 1991 Inaugural Women's
Rugby World Cup Championship in Cardiff, Wales where the United States defeated England in the Final to take gold and the 1994 Women's Rugby World Cup in
Edinburgh, Scotland where the Eagles fell to England taking second place.
</item 20>
=== END ITEM id=d446e5b5d59c1d91 ===
