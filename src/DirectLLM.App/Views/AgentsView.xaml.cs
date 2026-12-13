using DirectLLM.App.Localization;
using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Views;

/// <summary>The Agents page (docs/design-app.md 3.9).</summary>
public sealed partial class AgentsView : UserControl
{
    public AgentsView(AgentsViewModel agents)
    {
        Agents = agents;
        InitializeComponent();
    }

    public AgentsViewModel Agents { get; }

    /// <summary>Launch's menu: the recent folders, then Browse.</summary>
    private void LaunchMenu_Opening(object sender, object e)
    {
        var menu = (MenuFlyout)sender;
        if (menu.Target?.DataContext is not AgentCardViewModel card)
        {
            return;
        }
        menu.Items.Clear();
        foreach (string folder in card.RecentFolders)
        {
            var item = new MenuFlyoutItem { Text = folder, Command = card.LaunchInCommand, CommandParameter = folder };
            menu.Items.Add(item);
        }
        if (card.RecentFolders.Count > 0)
        {
            menu.Items.Add(new MenuFlyoutSeparator());
        }
        menu.Items.Add(new MenuFlyoutItem { Text = Loc.Get("Agents_Browse"), Command = card.BrowseCommand, Icon = new FontIcon { Glyph = "" } });
    }
}
